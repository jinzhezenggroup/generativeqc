"""Host control-flow contracts, NOT native SCF/numerical qualification.

The tiny C++ harness compiles the actual HF and DFT retry control statements
extracted from their production owners. Scientific providers and publication
are explicit doubles. This catches retry/option/counter drift without linking
an old library or claiming that a real density/energy was evaluated.
"""

from __future__ import annotations

import ctypes
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from _cpp_source_support import cpp_function_definition

ROOT = Path(__file__).resolve().parents[2]


def between(text: str, begin: str, end: str) -> str:
    """Fail closed when a production seam moves instead of testing stale code."""
    start = text.index(begin)
    return text[start : text.index(end, start)]


def dft_initial_guess_policy(source: str) -> str:
    """Extract the accessor itself, independent of the next force capability."""
    # Start at the return type to omit the optional [[nodiscard]] attribute,
    # which the deliberately limited C++ contract parser does not consume.
    begin = source.index(
        "const std::optional<scf::initial_guess::PreliminaryOptions>& initial_guess_policy("
    )
    return cpp_function_definition(source[begin:], "initial_guess_policy")


def control_sources() -> tuple[str, str, str, str]:
    hf = (ROOT / "src/scf/fleet.cpp").read_text()
    dft = (ROOT / "src/methods/dft_method.cpp").read_text()
    hf_retry = between(
        hf,
        "    const bool has_warm_density = item.warm_start_used;",
        "    finish_item(system_index, execution_system);",
    )
    dft_retry = (
        between(
            dft,
            "    for (unsigned attempt = 0; attempt < 2; ++attempt)",
            "#if GENERATIVEQC_HAS_CUDA\n      while",
        )
        + "\n}\n"
    )
    dft_options = between(
        dft,
        "    const auto* seed =\n        initial_density ? initial_density",
        "    scf::ScfResult native;",
    )
    dft_policy = dft_initial_guess_policy(dft)
    return hf_retry, dft_retry, dft_options, dft_policy


def hf_bucket_retry_sources() -> tuple[str, str]:
    """Execute the production direct/DF item loops with explicit provider doubles."""
    source = (ROOT / "src/scf/fleet.cpp").read_text()
    direct = between(
        source,
        "        for (std::size_t slot = 0; slot < cuda_results.size(); ++slot) {",
        "\n      }\n    } else if (cuda_density_fitting_enabled_)",
    )
    fitted = between(
        source,
        "        for (std::size_t slot = 0; slot < df_results.size(); ++slot) {",
        "\n      }\n    } else if (worker_count == 1)",
    )
    return direct, fitted


@pytest.mark.parametrize(
    "neighbor",
    ["supports_native_pbe_force", "supports_native_gga_force", "other_capability"],
)
def test_dft_policy_extraction_ignores_neighbor(neighbor: str) -> None:
    """Neighbor names and braces in comments/literals cannot move the seam."""
    policy = dft_initial_guess_policy((ROOT / "src/methods/dft_method.cpp").read_text())
    changed = policy.replace(
        "return options_.preliminary_guess;",
        "// brace } must not end the accessor\n"
        '    [[maybe_unused]] const char* marker = "}";\n'
        "    return options_.preliminary_guess;",
    )
    source = changed + f"\n bool {neighbor}() {{ return false; }}\n"
    assert dft_initial_guess_policy(source).strip() == changed.strip()
    mutated = changed.replace(
        "return options_.preliminary_guess;", "return other_policy;"
    )
    assert "return other_policy;" in dft_initial_guess_policy(mutated)


def test_dft_policy_extraction_rejects_missing_or_ambiguous_accessor() -> None:
    policy = dft_initial_guess_policy((ROOT / "src/methods/dft_method.cpp").read_text())
    with pytest.raises(ValueError):
        dft_initial_guess_policy(
            policy.replace("initial_guess_policy", "missing_policy")
        )
    with pytest.raises(ValueError):
        dft_initial_guess_policy(policy + "\n" + policy)


def test_retry_seams_keep_preparation_opt_in_and_raw_seed_admission() -> None:
    hf, _, options, _ = control_sources()
    assert "if (warm_retry) attempt_options.preliminary_guess.reset();" in hf
    assert "attempt_options," in hf
    assert (
        "if (!allow_preliminary) execution_options.preliminary_guess.reset();"
        in options
    )
    source = (ROOT / "src/scf/preliminary_guess.cpp").read_text()
    preparation = between(
        source,
        "std::optional<std::vector<double>> prepare_impl",
        "\n}\n}  // namespace",
    )
    assert (
        "admit_preliminary_density(target, std::move(preliminary.density))"
        in preparation
    )
    admission = between(
        source,
        "std::vector<double> admit_preliminary_density",
        "\nvoid validate_preliminary_options",
    )
    assert "solver::validate_seed(target.one_electron().overlap, density" in admission
    assert "normalized_warm_density" not in admission
    assert (
        "admissible_minao_density(system, ints, x, projected.density, eigen)"
        in preparation
    )
    assert "solver::validate_seed(ints.overlap, density, ints.nbf," in preparation
    assert (
        "{static_cast<unsigned>(system.electron_count)}, 2.0, eigen, products)"
        in preparation
    )
    assert "symmetric_overlap(ints.overlap, ints.nbf, eigen)" in preparation


# Borrowed owner callbacks are executed in test_ks_seed_preparation_control.py.
# Real-device seed admission independently checks the provider route and raw
# density preservation; avoid duplicating those checks with source spellings.


HARNESS = r"""
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
#include "generativeqc/generativeqc.hpp"
#include "methods/method.hpp"
#include "methods/execution_failure.hpp"
#include "dft/scf_diagnostic.hpp"
#include "scf/initial_guess/preliminary_types.hpp"
#include "scf/fleet_item.hpp"
#include "scf/rks_cold_fock.hpp"
using generativeqc::methods::MethodError;
using generativeqc::methods::item_exception_status;
using generativeqc::methods::item_exception_detail;
using generativeqc::methods::retryable_seed_failure;
namespace scf = generativeqc::scf;
namespace initial_guess = scf::initial_guess;
using scf::execute_fleet_item_attempt;
using scf::FleetItemResult;
using scf::retry_fleet_item_cold;
namespace core { struct System {}; }
namespace runtime {
struct CpuRetainedCapacity { explicit CpuRetainedCapacity(std::size_t) {} };
template <class T> std::size_t vector_bytes(const std::vector<T>& values) {
  return values.capacity() * sizeof(T);
}
}
enum class FockBackend { Cpu, Cuda };
struct Strategy { FockBackend backend{FockBackend::Cpu}; };
bool policy_enabled = true;
bool shared_policy_enabled = true;
struct Options {
  std::optional<initial_guess::PreliminaryOptions> preliminary_guess{std::in_place};
  std::optional<Strategy> resolved_fock_build{std::in_place};
  explicit Options(bool enabled = policy_enabled) {
    if (!enabled) preliminary_guess.reset();
  }
};
using Native = scf::ScfResult;
struct Warm { std::vector<double> density{1}; };
struct Item : scf::FleetItemResult {
  std::exception_ptr failure;
};
std::string scenario;
unsigned calls{}, preparations{}, damped_calls{};
std::vector<bool> policies, seeds;

Native solve(const Options& options, const std::vector<double>* seed) {
  ++calls;
  policies.push_back(options.preliminary_guess.has_value());
  seeds.push_back(seed != nullptr);
  if (options.preliminary_guess && !seed) ++preparations;
  if (calls == 1 && scenario == "typed_numerical")
    throw MethodError(GENERATIVEQC_STATUS_NUMERICAL_FAILURE, "typed seed failure");
  if (calls == 1 && scenario == "device_error")
    throw MethodError(GENERATIVEQC_STATUS_CUDA_ERROR, "device failure");
  if (calls == 1 && scenario == "runtime_error") throw std::runtime_error("warm failure");
  if (calls == 2 && scenario == "core_runtime_error") throw std::runtime_error("core failure");
  if (calls == 2 && scenario == "core_driver_error")
    throw generativeqc::Error(GENERATIVEQC_STATUS_CUDA_ERROR, "cold driver failure");
  if ((calls == 1 && scenario == "bad_alloc") ||
      (calls == 2 && scenario == "core_bad_alloc")) throw std::bad_alloc();
  Native result;
  result.converged = calls > 1 || scenario == "success";
  result.iterations = calls == 1 ? 7 : 3;
  result.fock_builds = calls == 1 ? (std::uint64_t{1} << 33) + 7 : 5;
  if (options.preliminary_guess) {
    result.preliminary_guess.requested_kind = 1;
    result.preliminary_guess.outcome = initial_guess::PreliminaryOutcome::ExplicitDensity;
    result.preliminary_guess.target_attempts = 1;
  }
  return result;
}
core::System auxiliary_for_geometry(int, const core::System&) { return {}; }
Native run_fock_strategy_cached(int, const core::System&, const core::System*,
                               const Options& options, int,
                               const std::vector<double>* seed, int*) {
  return solve(options, seed);
}
Item run_hf() {
  Item item;
  item.warm_start_used = true;
  Options execution_options(shared_policy_enabled);
  // Native resolution has already selected this item's policy at the seam.
  Options item_options;
  std::vector<std::optional<Warm>> warm_densities_{Warm{}};
  std::vector<int> independent_fock_plans_{0}, cuda_df_orthogonalizers_;
  std::size_t system_index = 0;
  int auxiliary_template_ = 0, device_id_ = -1;
  core::System execution_system;
  const auto initial_density = [&](std::size_t index) {
    return &warm_densities_[index]->density;
  };
  // HF_RETRY
  return item;
}
struct RhfBucketItem {
  generativeqc_status status{};
  Native scf;
  bool fock_only_diagnostic{};
};
void destroy_rhf_cuda_bucket_plan(int*) {}
std::vector<RhfBucketItem> run_rhf_cuda_bucket(
    const std::vector<core::System>&, const Options& options,
    const std::vector<const std::vector<double>*>& seeds, int, bool) {
  auto native = solve(options, seeds.at(0));
  const auto status = native.converged ? GENERATIVEQC_STATUS_SUCCESS
                                       : GENERATIVEQC_STATUS_SCF_NOT_CONVERGED;
  native.precision.operator_work_counters_valid = true;
  native.precision.strict_stage_fock_builds = native.fock_builds;
  return {{status, std::move(native), false}};
}
auto run_uhf_cuda_bucket(const std::vector<core::System>& systems, const Options& options,
                         const std::vector<const std::vector<double>*>& seeds, int device,
                         bool profile) {
  return run_rhf_cuda_bucket(systems, options, seeds, device, profile);
}
Native run_rhf_density_fitting_cuda(const core::System&, const core::System&,
                                    const Options& options, int,
                                    const std::vector<double>* seed, int*) {
  return solve(options, seed);
}
Native run_uhf_density_fitting_cuda(const core::System& system, const core::System& auxiliary,
                                    const Options& options, int device,
                                    const std::vector<double>* seed, int* overlap) {
  return run_rhf_density_fitting_cuda(system, auxiliary, options, device, seed, overlap);
}
Item run_hf_bucket(bool fitted) {
  Options execution_options(policy_enabled);
  const std::vector<double> density{1};
  std::vector<Item> results(1);
  auto& item = results[0];
  item.warm_start_used = true;
  execute_fleet_item_attempt(item, [&] {
    item.scf = solve(execution_options, &density);
    item.status = item.scf.converged ? GENERATIVEQC_STATUS_SUCCESS
                                     : GENERATIVEQC_STATUS_SCF_NOT_CONVERGED;
  });
  std::vector<RhfBucketItem> cuda_results{{item.status, std::move(item.scf), false}};
  auto df_results = cuda_results;
  std::vector<core::System> cuda_systems(1), df_systems(1);
  std::vector<std::size_t> original_indices{0};
  std::vector<int*> cuda_bucket_plans_(1, nullptr);
  std::vector<int> cuda_df_orthogonalizers_(1);
  std::size_t bucket = 0;
  int device_id_ = 0, auxiliary_template_ = 0;
  const auto method_ = GENERATIVEQC_METHOD_RHF;
  const auto finish_item = [](std::size_t, const core::System&) {};
  if (fitted) {
    // HF_DF_RETRY
  } else {
    // HF_DIRECT_RETRY
  }
  return results[0];
}
struct StubKsPlan {
  Options options_;
  std::vector<double> warm_{1};
  // DFT_POLICY
  void invalidate_final_state() { std::abort(); }
  Native run_host(const std::vector<double>* initial_density, bool reuse_warm,
             bool update_warm, bool allow_preliminary,
             const scf::RksColdFockDamping* cold_damping) {
    // DFT_OPTIONS
    if (cold_damping) ++damped_calls;
    return solve(execution_options, seed);
  }
};
struct Calculation {
  struct { unsigned iterations{}; } convergence;
  std::size_t fock_builds{};
  std::optional<generativeqc::dft::ScfDiagnostic> ks_diagnostic;
};
struct BatchResult : Item { Calculation calculation; std::string detail; };
struct KsItem {
  std::exception_ptr failure;
  std::unique_ptr<StubKsPlan> plan{std::make_unique<StubKsPlan>()};
  std::optional<Warm> warm{Warm{}};
  bool resident_warm{};
};
Item run_dft(bool resident, bool cold) {
  Options options_(shared_policy_enabled);
  const struct { bool cosx_v1{}; } execution_plan_;
  bool warm_enabled_ = true, warm_updates_ = true;
  const std::optional<scf::RksColdFockDamping> cold_damping_{{2, 0.2}};
  std::vector<KsItem> items_(1);
  items_[0].resident_warm = resident;
  std::vector<BatchResult> results(1);
  std::vector<scf::CoulombExchangeWork> target_coulomb_exchange_work(
      1, scf::CoulombExchangeWork::empty());
  results[0].warm_start_used = !cold;
  std::vector<bool> ready(1, true);
  std::vector<std::optional<std::vector<double>>> preliminary_seeds(1);
  std::vector<initial_guess::PreliminaryDiagnostic> preliminary_diagnostics(1);
  std::vector<bool> preliminary_requested(1, false);
  auto size = [] { return std::size_t{1}; };
  auto host_numeric_capacity = [](std::size_t) { return std::size_t{}; };
  const auto finish = [&](std::size_t i, Native native) {
    auto& result = results[i];
    result.calculation.convergence.iterations = native.iterations;
    result.calculation.fock_builds = native.fock_builds;
    result.status = native.converged ? GENERATIVEQC_STATUS_SUCCESS : GENERATIVEQC_STATUS_NOT_CONVERGED;
    result.scf = std::move(native);
  };
  // DFT_RETRY
  results[0].failure = items_[0].failure;
  return results[0];
}
int main(int argc, char** argv) {
  const std::string route = argv[1];
  if (route == "layout") {
    using D = generativeqc_initial_guess_diagnostic;
    std::cout << "{\"size\":" << sizeof(D)
              << ",\"preliminary_fock_builds\":" << offsetof(D, preliminary_fock_builds)
              << ",\"discarded_target_fock_builds\":" << offsetof(D, discarded_target_fock_builds)
              << ",\"work_counters_complete\":" << offsetof(D, work_counters_complete) << "}";
    return 0;
  }
  scenario = argv[2];
  policy_enabled = argc < 4 || std::string(argv[3]) != "disabled";
  shared_policy_enabled = argc < 5 ? policy_enabled : std::string(argv[4]) != "disabled";
  const auto item = route == "hf" ? run_hf()
                    : route == "hf-direct" ? run_hf_bucket(false)
                    : route == "hf-df" ? run_hf_bucket(true)
                    : run_dft(route == "dft-resident", route == "dft-cold");
  std::string detail;
  if (item.failure) {
    try { std::rethrow_exception(item.failure); }
    catch (const std::exception& error) { detail = error.what(); }
  }
  const auto& d = item.scf.preliminary_guess;
  std::cout << "{\"calls\":" << calls << ",\"preparations\":" << preparations
            << ",\"status\":" << item.status << ",\"oom\":" << GENERATIVEQC_STATUS_OUT_OF_MEMORY
            << ",\"success\":" << GENERATIVEQC_STATUS_SUCCESS
            << ",\"numerical_failure\":" << GENERATIVEQC_STATUS_NUMERICAL_FAILURE
            << ",\"device_error\":" << GENERATIVEQC_STATUS_CUDA_ERROR
            << ",\"detail\":\"" << detail << "\""
            << ",\"fallback\":" << item.warm_start_fallback
            << ",\"kind\":" << d.requested_kind
            << ",\"outcome\":" << static_cast<unsigned>(d.outcome)
            << ",\"attempts\":" << d.target_attempts
            << ",\"discarded_iterations\":" << d.discarded_target_iterations
            << ",\"discarded_focks\":" << d.discarded_target_fock_builds
            << ",\"complete\":" << d.work_counters_complete
            << ",\"final_focks\":" << item.scf.fock_builds
            << ",\"first_policy\":" << policies.front()
            << ",\"last_policy\":" << policies.back()
            << ",\"first_seed\":" << seeds.front()
            << ",\"last_seed\":" << seeds.back()
            << ",\"damped_calls\":" << damped_calls << "}";
}
"""


@pytest.fixture(scope="module")
def host_control_harness(tmp_path_factory: pytest.TempPathFactory) -> Path:
    ccache = shutil.which(os.environ.get("CCACHE", "ccache"))
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if ccache is None or compiler is None:
        pytest.skip("source-control harness requires ccache and a C++20 compiler")
    subprocess.run([ccache, "--version"], check=True, capture_output=True)
    hf, dft, options, policy = control_sources()
    direct, fitted = hf_bucket_retry_sources()
    source = HARNESS.replace("// HF_RETRY", hf).replace("// DFT_RETRY", dft)
    source = source.replace("// HF_DIRECT_RETRY", direct)
    source = source.replace("// HF_DF_RETRY", fitted)
    source = source.replace("// DFT_OPTIONS", options)
    source = source.replace("// DFT_POLICY", policy)
    directory = tmp_path_factory.mktemp("preliminary-control")
    path = directory / "control.cpp"
    object_path = directory / "control.o"
    binary = directory / "control"
    path.write_text(source)
    subprocess.run(
        [
            ccache,
            compiler,
            "-std=c++20",
            "-O0",
            "-DGENERATIVEQC_HAS_CUDA=0",
            "-I",
            str(ROOT / "include"),
            "-I",
            str(ROOT / "src"),
            "-c",
            str(path),
            "-o",
            str(object_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [compiler, str(object_path), "-o", str(binary)],
        check=True,
        capture_output=True,
        text=True,
    )
    return binary


def probe(
    binary: Path,
    route: str,
    scenario: str = "success",
    *,
    policy: bool = True,
    shared_policy: bool | None = None,
) -> dict:
    if shared_policy is None:
        shared_policy = policy
    completed = subprocess.run(
        [
            str(binary),
            route,
            scenario,
            "enabled" if policy else "disabled",
            "enabled" if shared_policy else "disabled",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(completed.stdout)


@pytest.mark.parametrize("route", ["hf", "dft-imported", "dft-resident"])
@pytest.mark.parametrize(
    "scenario", ["success", "nonconverged", "runtime_error", "typed_numerical"]
)
@pytest.mark.parametrize("shared_policy", [True, False])
def test_actual_warm_retry_controls_use_only_core_and_count_work(
    host_control_harness: Path, route: str, scenario: str, shared_policy: bool
) -> None:
    result = probe(host_control_harness, route, scenario, shared_policy=shared_policy)
    assert result["damped_calls"] == 0
    if route.startswith("dft") and scenario == "runtime_error":
        assert result["calls"] == 1 and result["status"] == result["numerical_failure"]
        assert result["first_seed"] and result["last_seed"]
        assert result["first_policy"] and result["last_policy"]
        assert result["preparations"] == 0 and not result["fallback"]
        assert result["kind"] == 0 and result["attempts"] == 0
        assert result["detail"] == "warm failure"
        return
    retry = scenario != "success"
    assert result["calls"] == 1 + retry
    assert result["preparations"] == 0
    assert result["first_policy"] and result["first_seed"]
    assert result["last_policy"] == (not retry)
    assert result["last_seed"] == (not retry)
    assert result["status"] == result["success"]
    assert result["fallback"] == retry
    assert result["kind"] == 1 and result["outcome"] == 1
    assert result["attempts"] == 1 + retry
    assert result["complete"] == (scenario not in {"runtime_error", "typed_numerical"})
    assert result["discarded_iterations"] == (7 if scenario == "nonconverged" else 0)
    assert result["discarded_focks"] == (
        (1 << 33) + 7 if scenario == "nonconverged" else 0
    )


def test_ks_damping_is_forwarded_only_to_a_fresh_cold_solve(
    host_control_harness: Path,
) -> None:
    """A fresh CPU solve is eligible; a discarded warm attempt is not."""
    result = probe(host_control_harness, "dft-cold", policy=False)
    assert result["calls"] == 1 and result["damped_calls"] == 1
    assert result["status"] == result["success"] and not result["first_seed"]


@pytest.mark.parametrize("route", ["hf", "dft-imported", "dft-resident"])
@pytest.mark.parametrize("scenario,calls", [("bad_alloc", 1), ("core_bad_alloc", 2)])
@pytest.mark.parametrize("shared_policy", [True, False])
def test_actual_warm_retry_controls_never_retry_allocation_failure(
    host_control_harness: Path,
    route: str,
    scenario: str,
    calls: int,
    shared_policy: bool,
) -> None:
    result = probe(host_control_harness, route, scenario, shared_policy=shared_policy)
    assert result["calls"] == calls
    assert result["preparations"] == 0
    assert result["status"] == result["oom"]


@pytest.mark.parametrize("route", ["hf", "dft-imported", "dft-resident"])
@pytest.mark.parametrize("shared_policy", [True, False])
def test_failed_core_retry_is_terminal_for_active_preliminary_policy(
    host_control_harness: Path, route: str, shared_policy: bool
) -> None:
    result = probe(
        host_control_harness, route, "core_runtime_error", shared_policy=shared_policy
    )
    assert result["calls"] == 2
    assert result["preparations"] == 0
    assert result["status"] == result["numerical_failure"]
    assert result["first_policy"] and not result["last_policy"]


@pytest.mark.parametrize(
    "scenario,calls,status",
    [
        ("bad_alloc", 1, "oom"),
        ("core_bad_alloc", 2, "oom"),
        ("core_runtime_error", 2, "numerical_failure"),
    ],
)
@pytest.mark.parametrize("shared_policy", [True, False])
def test_disabled_hf_policy_uses_the_same_bounded_outer_retry(
    host_control_harness: Path,
    scenario: str,
    calls: int,
    status: str,
    shared_policy: bool,
) -> None:
    result = probe(
        host_control_harness, "hf", scenario, policy=False, shared_policy=shared_policy
    )
    assert result["calls"] == calls
    assert result["status"] == result[status]
    assert not result["first_policy"] and not result["last_policy"]
    assert result["preparations"] == 0 and result["kind"] == 0


@pytest.mark.parametrize("route", ["dft-imported", "dft-resident"])
@pytest.mark.parametrize(
    "scenario,calls,status",
    [
        ("success", 1, "success"),
        ("nonconverged", 2, "success"),
        ("runtime_error", 1, "numerical_failure"),
        ("typed_numerical", 2, "success"),
        ("device_error", 1, "device_error"),
        ("bad_alloc", 1, "oom"),
        ("core_bad_alloc", 2, "oom"),
        ("core_runtime_error", 2, "numerical_failure"),
    ],
)
def test_disabled_dft_item_policy_does_not_inherit_shared_diagnostics(
    host_control_harness: Path, route: str, scenario: str, calls: int, status: str
) -> None:
    result = probe(
        host_control_harness, route, scenario, policy=False, shared_policy=True
    )
    assert result["calls"] == calls
    assert result["status"] == result[status]
    assert not result["first_policy"] and not result["last_policy"]
    assert result["preparations"] == 0 and result["kind"] == 0
    assert result["attempts"] == 0 and result["outcome"] == 0


def test_widened_diagnostic_ctypes_layout_matches_public_c_header(
    host_control_harness: Path,
) -> None:
    from generativeqc import _native

    native = probe(host_control_harness, "layout")
    descriptor = _native.InitialGuessDiagnosticDescriptor
    assert native.pop("size") == ctypes.sizeof(descriptor)
    for name, offset in native.items():
        assert getattr(descriptor, name).offset == offset


@pytest.mark.parametrize("route", ["hf", "hf-direct", "hf-df"])
@pytest.mark.parametrize(
    "scenario", ["core_runtime_error", "core_bad_alloc", "core_driver_error"]
)
def test_failed_hf_cold_attempt_retains_an_incomplete_work_census(
    host_control_harness: Path, route: str, scenario: str
) -> None:
    result = probe(host_control_harness, route, scenario)
    assert result["calls"] == 2 and result["fallback"]
    assert result["attempts"] == 2 and not result["complete"]
    assert result["discarded_iterations"] == 7
    assert result["discarded_focks"] == (1 << 33) + 7
    assert result["final_focks"] == 0
    expected_status = {
        "core_bad_alloc": "oom",
        "core_driver_error": "device_error",
        "core_runtime_error": "numerical_failure",
    }[scenario]
    assert result["status"] == result[expected_status]
    assert not result["last_policy"] and not result["last_seed"]


@pytest.mark.parametrize("route", ["hf-direct", "hf-df"])
def test_returned_hf_cold_attempt_preserves_complete_work_census(
    host_control_harness: Path, route: str
) -> None:
    result = probe(host_control_harness, route, "nonconverged")
    assert result["calls"] == 2 and result["status"] == result["success"]
    assert result["attempts"] == 2 and result["complete"]
    assert result["discarded_focks"] == (1 << 33) + 7
    assert result["final_focks"] == 5
