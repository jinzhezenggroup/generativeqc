"""A failed KS proposal cannot keep an intermediate orbital frame eligible.

This probe covers retained warm/fitted-factor state. Production KS no longer
publishes occupied-XC frames; the complete native control tests cover that
matrix-only contract without inventing a retired field in this test double.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from conftest import NativeCxx

ROOT = Path(__file__).resolve().parents[2]


def _method(source: str, signature: str) -> str:
    start = source.index(signature)
    brace = source.index("{", start)
    depth = 1
    end = brace + 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    return source[start:end]


@pytest.fixture(scope="module")
def orbital_probe(
    tmp_path_factory: pytest.TempPathFactory, native_cxx: NativeCxx
) -> Path:
    source = (ROOT / "src/dft/cuda_ks.cpp").read_text()
    methods = "\n".join(
        _method(source, signature)
        for signature in (
            "  void invalidate_warm_orbitals()",
            "  void restore_held_fitted_factor()",
            "  void clear_warm_state()",
            "  void publish_warm_seed()",
            "  void audit_phase_source()",
            "  void retire_phase_source(bool audit)",
            "  void enqueue()",
            "  bool finish()",
        )
    )
    legacy = _method(source, "  bool finish_legacy()")
    # Anchor the completed publication owner, independently of the energy
    # representation updated afterward. Earlier retry branches clear the same
    # flag at deeper indentation and must not truncate the owner.
    completion = "\n    pending_incremental_delta = false;"
    end = legacy.index(completion) + len(completion)
    begin = legacy.rfind("\n    try {\n", 0, end)
    assert begin >= 0
    # Compile the actual accepted-proposal copy/exception block and entry
    # guards. Only the CUDA calls and unrelated solver stages are test doubles.
    publication = legacy[begin + 1 : end]
    harness = (
        r"""
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include "scf/coulomb_exchange_work.hpp"
#include "scf/solver/occupation_policy.hpp"
constexpr int cudaMemcpyDeviceToDevice = 3;
int copies = 0, fail_copy = 0, fences = 0;
int cudaMemcpyAsync(void* target, const void* source, std::size_t bytes, int kind, void*) {
  assert(kind == cudaMemcpyDeviceToDevice);
  if (++copies == fail_copy) return 1;
  std::memcpy(target, source, bytes);
  return 0;
}
int cudaStreamSynchronize(void*) { ++fences; return 0; }
void check(int status, const char* detail = "injected copy failure") {
  if (status) throw std::runtime_error(detail);
}
namespace scf {
struct PreparedCudaOccupiedFockBinding {};
inline std::optional<double> unrestricted_spin_squared_from_overlap_trace(
    std::size_t, std::size_t, double) noexcept {
  return 0.0;
}
}
namespace runtime::cuda_trace { void trace_counter(const char*, std::uint64_t) {} }
struct Owner {
  bool is_pending = false;
  struct Source {
    bool fail_audit = false, audited = false;
    std::uint64_t completed = 0;
    bool active() const { return true; }
    int audit() { audited = true; return fail_audit ? 1 : 0; }
    void observe_completed(std::uint64_t actions) { completed += actions; }
  };
  std::unique_ptr<Source> phase_source;
  bool phase_source_range{}, phase_source_hessian_reference{};
  double range_warm_energy{}, range_warm_energy_correction{};
  double phase_source_screening = 1e-8;
  bool range_source_active() const { return phase_source_range && bool(phase_source); }
  struct Region {
    bool bound = true;
    void invalidate() { bound = false; }
  } device_chunk_region, solver_region_executor;
  struct {
    std::size_t provider_device_bytes = 512, retained_host_numeric_bytes = 128;
  } resource;
  std::size_t phase_device_bytes = 256, phase_host_bytes = 64;
  std::uint64_t phase_submitted_begin = 1;
  int rebases = 0;
  bool device_chunk_mode = false, is_active = true, is_failed = false;
  bool warm_ready = true, warm_orbitals_ready = false, warm_updates = true;
  bool warm_orbitals_are_ao = false;
  bool warm_energy_baseline = false, final_state_ready = false;
  bool warm_incumbent_deferred = false;
  std::array<double, 3> warm_xc_totals{};
  bool defer_range_warm_energy() const { return false; }
  bool fitted_exchange = false, occupied_fitted_factor_ready = false;
  bool occupied_xc_frame_ready = false;
  bool pending_fitted_occupied = false, final_fitted_projection_ready = false;
  // The occupied frame has a lifetime independent of the fitted projection.
  bool final_occupied_factor_ready = false;
  bool pending_incremental_delta = true;
  bool warm_factor_storage = false;
  scf::PreparedCudaOccupiedFockBinding warm_factor_binding{}, occupied_fock_binding{};
  std::uint64_t warm_density_generation = 0, warm_factor_generation = 0;
  std::uint64_t warm_factor_epoch = 0, warm_factor_owner = 0, owner = 1;
  std::size_t warm_factor_rank = 0;
  unsigned spins = 1;
  std::size_t occupations[2]{1, 0};
  struct { bool any_lower_precision() const { return false; } } precision_schedule;
  bool fitted_rsh_xc_warmup = false;
  bool warm_factor_replay = false;
  bool warm_factor_replay_enabled() const { return warm_factor_replay; }
  // This orbital-lifetime probe does not run the nonlocal initializer.
  bool confirm_nonlocal_stationary_density = false;
  bool confirm_direct_stationary_density = false;
  bool early_final_probe_ran = false;
  bool preserved_proposal_ao = false;
  bool root_restart = false;
  generativeqc::scf::solver::OpenShellRootFollowing root_following;
  double warm_energy = -41.0, warm_energy_correction = -0x1p-42;
  struct {
    double electronic_energy = -2569.0, electronic_energy_correction = 0x1p-43;
    double xc = -1.0, grid_electrons[2]{1.0, 1.0};
    double spin_overlap_trace = 0.0;
  } physical, last_physical;
  std::size_t elements = 8, matrix = 4;
  std::uint64_t final_generation = 0, generation = 7, solve_epoch = 11;
  struct {
    bool converged = false;
    double energy = 9000.0;
    std::optional<double> spin_squared;
    struct {
      std::uint64_t returned_solve_epoch = 0, returned_state_generation = 0;
    } precision_work;
    struct {
      generativeqc::scf::CoulombExchangeWork coulomb_exchange_work =
          generativeqc::scf::CoulombExchangeWork::empty();
    } dft_diagnostic;
  } output;
  struct {
    std::uint64_t warm_orbital_frames_retained = 0, warm_orbital_frame_invalidations = 0;
    std::uint64_t fitted_warm_factor_publications = 0;
    std::uint64_t submitted_iterations = 3, phase_resident_fock_actions = 0;
  } movement;
  double density[8], proposal[8], warm[8], warm_orbitals[8], tmp1[8], tmp2[8];
  void* stream = nullptr;
  std::string scenario;
  void rebase_warm_energy() {
    assert(phase_source && phase_source->audited);
    assert(!device_chunk_region.bound && !solver_region_executor.bound);
    ++rebases;
    if (scenario == "resident-rebase") throw std::runtime_error("energy rebase");
    warm_energy = -3000.0;
    warm_energy_correction = 0x1p-45;
  }
  void retain_final_fitted_projection() { final_fitted_projection_ready = true; }
  Owner() {
    std::fill_n(density, 8, 10.0);
    std::fill_n(warm_orbitals, 8, 10.0);
    std::fill_n(proposal, 8, 20.0);
    std::fill_n(tmp2, 8, 20.0);
    std::fill_n(warm, 8, 42.0);
  }
"""
        + methods
        + r"""
  void enqueue_legacy() {
    if (scenario == "enqueue") {
      is_failed = true;
      is_active = false;
      throw std::runtime_error("injected submission failure");
    }
  }
  void enqueue_device() { enqueue_legacy(); }
  bool finish_device() { return finish_legacy(); }
  bool finish_legacy() {
    // The precision handoff may fail before acquiring a lease, or after
    // publishing one. Neither preparation layer owns the solver state.
    if (scenario == "handoff-host") throw std::bad_alloc();
    if (scenario == "handoff-source") {
      phase_source = std::make_unique<Source>();
      throw std::runtime_error("injected strict source preparation failure");
    }
    if (scenario == "completion") {
      is_failed = true;
      is_active = false;
      throw std::runtime_error("injected completion failure");
    }
    if (scenario == "physical") {
      is_failed = true;
      is_active = false;
      return false;
    }
    if (scenario == "retry") return true;
"""
        + publication
        + r"""
    return is_active;
  }
};
int main(int argc, char** argv) {
  assert(argc == 4);
  Owner owner;
  owner.scenario = argv[1];
  const bool initially_ready = std::atoi(argv[2]) != 0;
  owner.warm_orbitals_ready = initially_ready;
  owner.elements = 4 * std::atoi(argv[3]);
  const auto& scenario = owner.scenario;
  if (scenario == "density") fail_copy = 1;
  if (scenario == "orbitals") fail_copy = 2;
  if (scenario == "converged") { owner.is_active = false; owner.output.converged = true; }
  if (scenario == "stationary-confirmation") {
    owner.confirm_direct_stationary_density = true;
    owner.occupied_fitted_factor_ready = true;
  }
  if (scenario == "early-final-rejection") {
    owner.early_final_probe_ran = true;
    std::fill_n(owner.tmp1, 8, -99.0);
    std::fill_n(owner.tmp2, 8, -99.0);
  }
  if (scenario == "early-final-rejection-preserved-ao") {
    owner.early_final_probe_ran = true;
    owner.preserved_proposal_ao = true;
    owner.fitted_exchange = true;
    owner.warm_factor_replay = true;
    std::fill_n(owner.tmp1, 8, 25.0);
    std::fill_n(owner.tmp2, 8, -99.0);
  }
  const bool resident = scenario.find("resident-") == 0;
  if (resident) {
    owner.phase_source = std::make_unique<Owner::Source>();
    owner.phase_source->fail_audit = scenario == "resident-audit";
    owner.is_active = false;
    owner.output.converged = scenario != "resident-unconverged";
    owner.warm_updates = scenario != "resident-frozen";
  }
  bool thrown = false, allocation_failure = false, runtime_failure = false;
  try {
    owner.enqueue();
    owner.finish();
  } catch (const std::bad_alloc&) {
    thrown = allocation_failure = true;
  } catch (const std::runtime_error&) {
    thrown = runtime_failure = true;
  }
  const bool failed = scenario == "density" || scenario == "orbitals" ||
      scenario == "enqueue" || scenario == "completion" || scenario == "physical" ||
      scenario == "handoff-host" || scenario == "handoff-source";
  const bool handoff_failure = scenario == "resident-audit" || scenario == "resident-rebase";
  assert(thrown == ((failed && scenario != "physical") || handoff_failure));
  assert(allocation_failure == (scenario == "handoff-host"));
  assert(runtime_failure == (thrown && scenario != "handoff-host"));
  if (resident) {
    const bool retained = !handoff_failure && scenario != "resident-unconverged";
    assert(static_cast<bool>(owner.phase_source) == retained);
    assert(!owner.device_chunk_region.bound && !owner.solver_region_executor.bound);
    assert(owner.resource.provider_device_bytes == (retained ? 512U : 256U));
    assert(owner.resource.retained_host_numeric_bytes == (retained ? 128U : 64U));
    if (retained) {
      assert(owner.phase_source->audited && owner.phase_source->completed == 2);
      assert(owner.movement.phase_resident_fock_actions == 2);
      assert(owner.phase_submitted_begin == owner.movement.submitted_iterations);
      assert(owner.phase_device_bytes == 256 && owner.phase_host_bytes == 64);
    } else {
      assert(owner.phase_device_bytes == 0 && owner.phase_host_bytes == 0);
    }
    if (handoff_failure) {
      assert(owner.is_failed && !owner.is_active && !owner.is_pending);
      assert(!owner.output.converged && !owner.final_state_ready && !owner.warm_ready);
      assert(owner.warm_energy == std::numeric_limits<double>::infinity());
      assert(owner.warm_energy_correction == 0.0 && !owner.warm_orbitals_ready);
      assert(fences >= 1);
    } else if (scenario == "resident-converged") {
      assert(owner.rebases == 1 && owner.warm_ready && owner.warm[0] == 10.0);
      assert(owner.warm_energy == -3000.0 && owner.warm_energy_correction == 0x1p-45);
      assert(owner.final_state_ready && owner.final_generation == owner.generation);
    } else {
      assert(owner.rebases == 0 && owner.warm_ready && owner.warm[0] == 42.0);
      assert(owner.warm_energy == -41.0 && owner.warm_energy_correction == -0x1p-42);
      assert(owner.final_state_ready == (scenario == "resident-frozen"));
    }
  } else if (failed) {
    assert(owner.is_failed && !owner.is_active && !owner.is_pending);
    assert(!owner.output.converged && !owner.final_state_ready);
    assert(!owner.final_occupied_factor_ready);
    assert(!owner.phase_source);
    if (scenario == "handoff-source") {
      assert(owner.resource.provider_device_bytes == 256);
      assert(owner.resource.retained_host_numeric_bytes == 64);
      assert(owner.phase_device_bytes == 0 && owner.phase_host_bytes == 0);
    }
    assert(!owner.warm_orbitals_ready);
    assert(owner.movement.warm_orbital_frame_invalidations == initially_ready);
    assert(owner.movement.warm_orbital_frames_retained == 0);
    assert(owner.warm_ready && owner.warm[0] == 42.0);
    assert(owner.warm_energy == -41.0 && owner.warm_energy_correction == -0x1p-42);
    if (scenario == "orbitals") {
      assert(owner.density[0] == 20.0 && owner.warm_orbitals[0] == 10.0);
      assert(fences >= 1);
    }
    // A new successful trajectory may bind a fresh frame after rejection.
    owner.scenario = "success";
    owner.is_active = true;
    owner.is_failed = false;
    fail_copy = 0;
    owner.enqueue();
    assert(owner.finish());
    assert(!owner.pending_incremental_delta);
    assert(owner.warm_orbitals_ready && owner.movement.warm_orbital_frames_retained == 1);
  } else if (scenario == "retry") {
    assert(owner.pending_incremental_delta);
    assert(owner.warm_orbitals_ready == initially_ready);
    assert(copies == 0 && owner.density[0] == 10.0);
    assert(owner.warm_energy == -41.0 && owner.warm_energy_correction == -0x1p-42);
  } else if (scenario == "stationary-confirmation") {
    assert(owner.is_active && !owner.output.converged && !owner.final_state_ready);
    assert(!owner.occupied_fitted_factor_ready && !owner.warm_orbitals_ready);
    assert(copies == 0 && owner.density[0] == 10.0);
    assert(owner.warm_ready && owner.warm[0] == 42.0);
    assert(owner.warm_energy == -41.0 && owner.warm_energy_correction == -0x1p-42);
  } else if (scenario == "early-final-rejection") {
    // Rejected canonical proof can overwrite iteration scratch, but must
    // preserve the next density and the independent last-good warm seed.
    assert(owner.is_active && !owner.output.converged && !owner.final_state_ready);
    assert(!owner.occupied_fitted_factor_ready && !owner.warm_orbitals_ready);
    assert(owner.density[0] == 20.0 && owner.warm_orbitals[0] == 10.0);
    assert(owner.warm_ready && owner.warm[0] == 42.0 && owner.warm_energy == -41.0);
    owner.early_final_probe_ran = false;
    owner.scenario = "success";
    std::fill_n(owner.tmp2, 8, 20.0);
    owner.enqueue();
    assert(owner.finish() && owner.warm_orbitals_ready);
    assert(owner.warm_orbitals[0] == 20.0);
  } else if (scenario == "early-final-rejection-preserved-ao") {
    // When tmp1 (AO canonical C) was preserved across a rejected speculative probe,
    // fitted occupied exchange retains the AO frame while XC occupied frame stays
    // disabled because tmp2 was overwritten by the probe.
    assert(owner.is_active && !owner.output.converged && !owner.final_state_ready);
    assert(owner.warm_orbitals_ready && owner.warm_orbitals_are_ao);
    assert(owner.occupied_fitted_factor_ready && !owner.occupied_xc_frame_ready);
    assert(owner.density[0] == 20.0 && owner.warm_orbitals[0] == 25.0);
    assert(owner.warm_ready && owner.warm[0] == 42.0 && owner.warm_energy == -41.0);
  } else if (scenario == "converged") {
    assert(owner.warm_ready && owner.warm[0] == 10.0);
    assert(owner.warm_energy == owner.physical.electronic_energy);
    assert(owner.warm_energy_correction == owner.physical.electronic_energy_correction);
    assert(owner.warm_orbitals_ready == initially_ready);
    assert(owner.final_state_ready && owner.final_generation == owner.generation);
    assert(owner.output.precision_work.returned_solve_epoch == owner.solve_epoch);
    assert(owner.output.precision_work.returned_state_generation == owner.final_generation);
  } else {
    assert(!owner.pending_incremental_delta);
    assert(owner.warm_orbitals_ready && owner.movement.warm_orbital_frames_retained == 1);
    for (std::size_t i = 0; i < owner.elements; ++i)
      assert(owner.density[i] == 20.0 && owner.warm_orbitals[i] == 20.0);
    assert(owner.warm_energy == -41.0 && owner.warm_energy_correction == -0x1p-42);
  }
  const auto before_clear = owner.movement.warm_orbital_frame_invalidations;
  const auto was_ready = owner.warm_orbitals_ready;
  owner.clear_warm_state();
  owner.clear_warm_state();
  assert(!owner.warm_ready && !owner.warm_orbitals_ready);
  assert(owner.warm_energy == std::numeric_limits<double>::infinity());
  assert(owner.warm_energy_correction == 0.0);
  assert(owner.movement.warm_orbital_frame_invalidations == before_clear + was_ready);
  if (resident) {
    owner.retire_phase_source(false);
    assert(owner.phase_source_screening == 0.0);
    owner.retire_phase_source(false);
    assert(owner.phase_source_screening == 0.0);
    assert(!owner.phase_source);
    assert(owner.resource.provider_device_bytes == 256);
    assert(owner.resource.retained_host_numeric_bytes == 64);
  }
}
"""
    )
    directory = tmp_path_factory.mktemp("ks-orbital-failure")
    cpp, executable = directory / "probe.cpp", directory / "probe"
    cpp.write_text(harness)
    native_cxx.build_executable(
        [cpp],
        executable,
        compile_args=("-std=c++17", "-Wall", "-Werror", f"-I{ROOT / 'src'}"),
        compile_timeout=30,
    )
    return executable


@pytest.mark.parametrize("spins", [1, 2])
@pytest.mark.parametrize("initially_ready", [False, True])
@pytest.mark.parametrize(
    "scenario",
    [
        "density",
        "orbitals",
        "enqueue",
        "completion",
        "handoff-host",
        "handoff-source",
        "physical",
        "success",
        "retry",
        "converged",
        "stationary-confirmation",
        "early-final-rejection",
        "early-final-rejection-preserved-ao",
        "resident-converged",
        "resident-frozen",
        "resident-unconverged",
        "resident-audit",
        "resident-rebase",
    ],
)
def test_failure_invalidates_only_the_intermediate_frame(
    orbital_probe: Path, scenario: str, initially_ready: bool, spins: int
) -> None:
    result = subprocess.run(
        [str(orbital_probe), scenario, str(int(initially_ready)), str(spins)],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
