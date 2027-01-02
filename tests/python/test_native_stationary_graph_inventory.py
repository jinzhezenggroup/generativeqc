"""MethodIR-driven native stationary graph packaging: no second method list."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from _cpp_source_support import cpp_function_definition

if TYPE_CHECKING:
    from conftest import NativeCxx

ROOT = Path(__file__).resolve().parents[2]
GENERATOR = ROOT / "tools/generate_native_stationary_cuda.py"


def generate(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(GENERATOR), *arguments],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )


def qualified(*arguments: str) -> tuple[str, ...]:
    result = generate(*arguments)
    assert result.returncode == 0, result.stderr
    return tuple(result.stdout.strip().split(";"))


def test_inventory_is_generated_from_compiler_method_ir() -> None:
    from generativeqc_compiler.method.stationary_native_cuda import (
        NATIVE_RVV10_PROFILES,
        native_stationary_profile,
    )

    native = qualified("--list-profiles")
    aot = qualified("--list-available-aot-profiles")
    assert native and len(native) == len(set(native))
    # Revised nonlocal graphs are native-only, not standalone AOT point profiles.
    assert set(native) - set(aot) == set(NATIVE_RVV10_PROFILES)
    for name in native:
        assert native_stationary_profile(name).plan.spin_blocks == (
            2 if name.endswith("_uks") else 1
        )
    assert native == qualified("--list-profiles")


def test_wb97x_d3_packages_the_electronic_graph_for_both_spins() -> None:
    from generativeqc_compiler.method.dispersion import D3Spec
    from generativeqc_compiler.method.ks_execution import compile_ks_execution_plan
    from generativeqc_compiler.method.spec import resolve_method
    from generativeqc_compiler.method.stationary_native_cuda import (
        native_stationary_model,
        native_stationary_profile,
    )

    code = 0x4000E
    profiles = tuple(f"libxc_{code}_{suffix}" for suffix in ("rks", "uks"))
    assert qualified("--list-sources", "--profiles", *profiles)
    for name, spin in zip(profiles, ("unpolarized", "polarized"), strict=True):
        full = compile_ks_execution_plan(resolve_method("WB97X-D3", spin=spin))
        electronic = compile_ks_execution_plan(
            native_stationary_profile(name).plan.method
        )
        assert len(full.post_scf) == 1 and isinstance(
            full.post_scf[0].specification, D3Spec
        )
        assert not electronic.post_scf
        assert electronic.semilocal == full.semilocal
        assert electronic.exchange == full.exchange
        assert electronic.nonlocal_correlation == full.nonlocal_correlation
        assert native_stationary_model(name)[0] == code


@pytest.mark.parametrize(
    "fused",
    (
        pytest.param(False, marks=pytest.mark.ci_nightly),
        True,
    ),
)
def test_group_generation_matches_declared_inventory_and_reuses_files(
    tmp_path: Path, fused: bool
) -> None:
    names = qualified("--list-profiles")
    assert len(names) >= 2
    selected = (names[0], names[-1])
    package = (
        "--profiles",
        *selected,
        "--fused-profiles",
        *((name for name in selected if name.startswith("libxc_")) if fused else ()),
    )
    output = tmp_path / "group"
    actual = generate("--all-profiles", "--output-dir", str(output), *package)
    assert actual.returncode == 0, actual.stderr
    declared = qualified("--list-sources", *package)
    assert {path.name for path in output.iterdir()} == set(declared)
    snapshots: dict[str, tuple[bytes, int]] = {}
    for filename in declared:
        candidate = output / filename
        snapshots[filename] = (candidate.read_bytes(), candidate.stat().st_mtime_ns)
    for name in selected:
        if name.startswith("libxc_") and not fused:
            continue
        candidate = output / f"native_{name}.cu"
        assert candidate.is_file()
        old = tmp_path / f"single_{name}.cu"
        separate = generate("--output", str(old), "--profile", name)
        assert separate.returncode == 0, separate.stderr
        assert candidate.read_bytes() == old.read_bytes()

    second = generate("--all-profiles", "--output-dir", str(output), *package)
    assert second.returncode == 0, second.stderr
    for filename in declared:
        candidate = output / filename
        assert (candidate.read_bytes(), candidate.stat().st_mtime_ns) == snapshots[
            filename
        ]


@pytest.mark.parametrize("profiles", [("invalid_profile",), ("pbe_rks", "pbe_rks")])
def test_invalid_or_duplicate_compiler_graph_selection_is_rejected(
    tmp_path: Path, profiles: tuple[str, ...]
) -> None:
    rejected = generate(
        "--all-profiles", "--output-dir", str(tmp_path), "--profiles", *profiles
    )
    assert rejected.returncode != 0
    assert not tuple(tmp_path.glob("*.cu"))


def test_prepared_admission_retains_graph_and_capacity(
    tmp_path: Path, native_cxx: NativeCxx
) -> None:
    """Execute the real admission guard with colliding diagnostic labels."""
    from generativeqc_compiler.method.stationary_native_cuda import (
        emit_native_stationary_registry_cpp,
    )
    from test_ks_point_batch_resources import (
        _configure_stationary_domains,
        _generate_stationary_nlc_parameters,
    )

    admission_header = (ROOT / "src/methods/dft_method_admission.hpp").read_text()
    admission_decl_match = re.search(
        r"const dft::CudaStationaryBinding\*\s+native_cuda_stationary_binding\([^;]+\)\s*noexcept;",
        admission_header,
    )
    assert admission_decl_match is not None
    production = (ROOT / "src/methods/dft_method_admission.cpp").read_text()
    admission = (
        admission_decl_match.group(0)
        + "\n"
        + cpp_function_definition(production, "native_cuda_stationary_binding")
    )
    _configure_stationary_domains(tmp_path)
    _generate_stationary_nlc_parameters(tmp_path)
    source = tmp_path / "graph_admission.cpp"
    source.write_text(
        "#include <memory>\n"
        '#include "scf/types.hpp"\n'
        '#include "scf/fock_precision.hpp"\n'
        '#include "dft/grid.hpp"\n'
        '#include "dft/application_precision.hpp"\n'
        '#include "dft/r2scan_cuda_selection.hpp"\n'
        '#include "dft/r2scan_rvv10_model.hpp"\n'
        '#include "dft/semilocal_family.hpp"\n'
        '#include "dft/cuda_stationary_capacity.hpp"\n'
        '#include "dft/host_range_program.hpp"\n'
        '#include "methods/named_ks_catalog.hpp"\n'
        + emit_native_stationary_registry_cpp(
            ("pbe_rks", "pbe_uks", "m06_2x_rks", "wb97mv_rks", "wb97mv_uks")
        )
        + r"""
namespace generativeqc::dft {
namespace generated {
std::span<const HostRangePoint> host_range_points() noexcept { return {}; }
}
std::size_t numeric(std::size_t, std::size_t, std::size_t, std::size_t,
                    std::size_t, std::size_t spin, std::size_t, bool cached) {
  return 1000 + 10 * spin + (cached ? 1000 : 0);
}
CudaStationaryBinding make_binding(unsigned spin) {
  CudaStationaryBinding value;
  value.profile = "same diagnostic label";
  value.spin_blocks = spin;
  value.geometry_max_lanes = value.geometry_max_threads = 32;
  value.geometry_max_scratch_bytes = 4096;
  value.ao_jets = 4;
  value.numeric_bytes = numeric;
  value.geometry_fp32 = +[](void*, const GridTaskView*, const double*, std::size_t,
                            std::size_t, const double*, const double*, std::uint64_t,
                            std::uint64_t, char*, std::size_t) { return 0; };
  value.model = {1, 4, spin, 3, 0.75, 1.0, 0.25};
  return value;
}
const CudaStationaryBinding& native_stationary_profile_pbe_rks() {
  static const auto binding = make_binding(1);
  return binding;
}
const CudaStationaryBinding& native_stationary_profile_pbe_uks() {
  static const auto binding = make_binding(2);
  return binding;
}
CudaStationaryBinding make_wb97mv_binding(unsigned spin) {
  auto binding = make_binding(spin);
  binding.model = {4, 3, spin, 3, 1.0, 1.0, 0.0, 0.15, 1.0, 0.3,
                   6.0, 0.01, 1.0, nlc::Vv10Variant::vv10};
  return binding;
}
const CudaStationaryBinding& native_stationary_profile_wb97mv_rks() {
  static const auto binding = make_wb97mv_binding(1);
  return binding;
}
const CudaStationaryBinding& native_stationary_profile_wb97mv_uks() {
  static const auto binding = make_wb97mv_binding(2);
  return binding;
}
const CudaStationaryBinding& native_stationary_profile_m06_2x_rks() {
  static const auto binding = [] {
    auto value = make_binding(1);
    value.model = {131522, 4, 1, 3, 1.0, 1.0, 0.54};
    return value;
  }();
  return binding;
}
}
namespace generativeqc::methods::detail {
struct NativeKsExecutionPlan {
  unsigned spin_channels{1}, functional{1}, domain{4};
  bool range_exchange{}, nonlocal_correlation{}, d4_correction{}, generated_split_hybrid{}, density_fitted_range_exchange{}, automatic_program{};
  double full_range_exchange{}, short_range_exchange{}, long_range_exchange{}, range_omega{};
  dft::nlc::Vv10Parameters nonlocal_parameters{};
  dft::SemilocalFamily semilocal_family{dft::SemilocalFamily::Pbe};
  named_ks::Dispersion dispersion{};
  bool user_point{};
  std::shared_ptr<const dft::CudaStationaryBinding> user_stationary;
};
unsigned ks_xc_functional_code(const NativeKsExecutionPlan& plan) { return plan.functional; }
unsigned ks_scf_domain_version(const NativeKsExecutionPlan& plan) { return plan.domain; }
bool ks_is_wb97x_rks(const NativeKsExecutionPlan& plan) noexcept {
  return plan.spin_channels == 1 &&
         dft::generated::is_wb97x_point(dft::generated::host_range_point(plan.functional)) &&
         !plan.d4_correction && !plan.dispersion.kind && !plan.dispersion.composite_profile;
}
"""
        + admission
        + r"""
}
int main() {
  using namespace generativeqc;
  using namespace generativeqc::methods::detail;
  for (const unsigned spin : {1U, 2U}) {
    NativeKsExecutionPlan plan;
    plan.spin_channels = spin;
    scf::ScfOptions options;
    options.precision_mode = GENERATIVEQC_PRECISION_FP64;
    options.semilocal_exchange_scale = 0.75;
    options.resolved_fock_build.emplace();
    auto& provider = *options.resolved_fock_build;
    provider.backend = scf::FockBackend::Cuda;
    provider.schedule = scf::FockSchedule::CudaIndependent;
    provider.spec.derivative_order = 0;
    provider.spec.spin = spin == 1 ? scf::FockSpin::Restricted : scf::FockSpin::Unrestricted;
    provider.spec.exchange.coefficient = spin == 1 ? -0.125 : -0.25;
    dft::GridSpec grid;
    const auto select = [&] { return native_cuda_stationary_binding(plan, options, grid, true, 1, 96, 12); };
    const auto* selected = select();
    const auto* expected = spin == 1 ? &dft::native_stationary_profile_pbe_rks()
                                     : &dft::native_stationary_profile_pbe_uks();
    if (selected != expected) return 1;
    const auto capacity = dft::cuda_stationary_capacity(*selected, 2, 2, 2, 4, 2);
    if (capacity.stationary_minimum_bytes != 1000 + 10 * spin ||
        capacity.stationary_cached_bytes != 2000 + 10 * spin) return 2;
    if (native_cuda_stationary_binding(plan, options, grid, false, 1, 96, 12) != expected ||
        native_cuda_stationary_binding(plan, options, grid, true, 2, 96, 12) != expected) return 3;
    if (native_cuda_stationary_binding(plan, options, grid, true, 2, 768, 96) != expected) return 14;
    if (native_cuda_stationary_binding(plan, options, grid, true, 2, 384, 48) != expected) return 15;
    if (native_cuda_stationary_binding(plan, options, grid, true, 3, 96, 12) != expected) return 26;
    if (native_cuda_stationary_binding(plan, options, grid, true, 3, 96, 12, false, core::kSphericalBasis) != expected) return 28;
    if (native_cuda_stationary_binding(plan, options, grid, true, 3, 96, 12, false, core::kCartesianBasis) != expected) return 29;
    if (native_cuda_stationary_binding(plan, options, grid, true, 4, 96, 12, false, core::kSphericalBasis)) return 40;
    if (native_cuda_stationary_binding(plan, options, grid, true, 4, 96, 12, false, core::kCartesianBasis)) return 41;
    options.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_CUDA;
    provider.spec.coulomb.approximation = provider.spec.exchange.approximation = scf::FockApproximation::DensityFitted;
    if (native_cuda_stationary_binding(plan, options, grid, true, 3, 96, 12) != expected) return 27;
    options.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_NONE;
    provider.spec.coulomb.approximation = provider.spec.exchange.approximation = scf::FockApproximation::Exact;
    // Automatic Libxc programs share the qualified Direct (all-electron l<=3
    // Cartesian or spherical; scalar ECP l<=2) and explicit CUDA DF (l<=3)
    // owners while rejecting scalar-ECP l=3 Direct and l>3 bases.
    plan.automatic_program = true;
    options.xc_execution_schedule = scf::ScfOptions::XcExecutionSchedule::DeviceFused;
    if (select() != expected) return 30;
    if (native_cuda_stationary_binding(plan, options, grid, false, 1, 96, 12) != expected) return 31;
    if (native_cuda_stationary_binding(plan, options, grid, false, 3, 96, 12, false, core::kSphericalBasis)) return 39;
    options.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_CUDA;
    provider.spec.coulomb.approximation = provider.spec.exchange.approximation = scf::FockApproximation::DensityFitted;
    if (select() != expected) return 32;
    if (native_cuda_stationary_binding(plan, options, grid, false, 3, 96, 12) != expected) return 52;
    if (native_cuda_stationary_binding(plan, options, grid, true, 3, 96, 12) != expected) return 35;
    if (native_cuda_stationary_binding(plan, options, grid, true, 4, 96, 12)) return 36;
    options.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_NONE;
    provider.spec.coulomb.approximation = provider.spec.exchange.approximation = scf::FockApproximation::Exact;
    if (native_cuda_stationary_binding(plan, options, grid, true, 2, 96, 12) != expected) return 33;
    if (native_cuda_stationary_binding(plan, options, grid, true, 3, 96, 12) != expected) return 37;
    if (native_cuda_stationary_binding(plan, options, grid, true, 3, 96, 12, false, core::kSphericalBasis) != expected) return 38;
    if (native_cuda_stationary_binding(plan, options, grid, true, 3, 96, 12, false, core::kCartesianBasis) != expected) return 42;
    if (native_cuda_stationary_binding(plan, options, grid, true, 4, 96, 12, false, core::kSphericalBasis)) return 43;
    if (select() != expected) return 34;
    plan.automatic_program = false;
    const auto mixed = dft::cuda_stationary_capacity(*selected, 2, 2, 2, 4, 2, true);
    const auto extra = 4 * (8 * 2 * 2 + 2 * 2) + dft::CudaGridStorage::provider_allowance;
    if (mixed.minimum_device_bytes != capacity.minimum_device_bytes ||
        mixed.stationary_cached_bytes != capacity.stationary_cached_bytes ||
        mixed.cached_grid_extra_bytes != extra ||
        mixed.cached_device_bytes != capacity.cached_device_bytes + extra) return 10;
    const auto receipt = dft::cuda_stationary_capacity_values(mixed);
    if(receipt[4] != receipt[0]+receipt[1]+receipt[2] ||
       receipt[5] != receipt[0]+receipt[1]+receipt[3]) return 11;
    ++plan.domain;
    if (select()) return 4;
    --plan.domain;
    provider.spec.exchange.coefficient *= 2;
    if (select()) return 5;
    provider.spec.exchange.coefficient /= 2;
    options.semilocal_exchange_scale = 0.5;
    if (select()) return 6;
    options.semilocal_exchange_scale = 0.75;
    grid.partition_iterations = 2;
    if (select()) return 7;
    grid.partition_iterations = 3;
    provider.backend = scf::FockBackend::Cpu;
    if (select()) return 8;
    provider.backend = scf::FockBackend::Cuda;
    if (select() != expected) return 9;
    options.precision_mode = GENERATIVEQC_PRECISION_AUTO;
    options.application_precision_budget = {1e-5, 1e-4, 3e-5};
    if (bool(select()) != (spin == 1)) return 12;
    if (bool(native_cuda_stationary_binding(plan, options, grid, true, 2, 384, 48)) != (spin == 1)) return 16;
    options.energy_tolerance = 1e-6;
    options.density_tolerance = 1e-4;
    options.screening_tolerance = 1e-10;
    if (bool(select()) != (spin == 1)) return 23;
    provider.schedule = scf::FockSchedule::CpuReference;
    if (select()) return 24;
    provider.schedule = scf::FockSchedule::CudaIndependent;
    options.energy_tolerance = 1.01e-6;
    if (select()) return 25;
    options.energy_tolerance = 1e-10;
    options.density_tolerance = 1e-8;
    options.screening_tolerance = 1e-12;
    options.precision_mode = GENERATIVEQC_PRECISION_FP64;
    if (select() != expected) return 17;
    options.precision_mode = GENERATIVEQC_PRECISION_AUTO;
    options.application_precision_budget[1] = 1e-7;
    if (select()) return 13;
  }
  NativeKsExecutionPlan split;
  split.generated_split_hybrid = true;
  split.functional = 131522;
  scf::ScfOptions options;
  options.precision_mode = GENERATIVEQC_PRECISION_FP64;
  options.resolved_fock_build.emplace();
  auto& provider = *options.resolved_fock_build;
  provider.backend = scf::FockBackend::Cuda;
  provider.spec.derivative_order = 0;
  provider.spec.spin = scf::FockSpin::Restricted;
  provider.spec.exchange.coefficient = -0.27;
  dft::GridSpec grid;
  const auto select = [&](std::size_t aos, std::size_t atoms, std::size_t angular) {
    return native_cuda_stationary_binding(split, options, grid, true, angular, aos, atoms);
  };
  const auto* expected = &dft::native_stationary_profile_m06_2x_rks();
  if (select(24, 3, 2) != expected || select(96, 12, 2) != expected) return 18;
  if (select(23, 3, 1) != expected || select(97, 12, 1) != expected || select(24, 1, 1) != expected ||
      select(96, 33, 1) != expected || select(96, 12, 3) != expected || select(96, 12, 4)) return 19;
  if (native_cuda_stationary_binding(split, options, grid, true, 3, 96, 12, false, core::kSphericalBasis) != expected) return 53;
  if (native_cuda_stationary_binding(split, options, grid, true, 3, 96, 12, false, core::kCartesianBasis) != expected) return 55;
  if (native_cuda_stationary_binding(split, options, grid, false, 2, 96, 12) != expected) return 54;
  split.spin_channels = 2;
  provider.spec.spin = scf::FockSpin::Unrestricted;
  provider.spec.exchange.coefficient = -0.54;
  if (select(24, 3, 1)) return 20;
  split.spin_channels = 1;
  provider.spec.spin = scf::FockSpin::Restricted;
  provider.spec.exchange.coefficient = -0.27;
  // Ordinary precision="auto" finishes strict FP64 physical Fock refinement and
  // is admitted to the native CUDA stationary binding without Python fallback.
  options.precision_mode = GENERATIVEQC_PRECISION_AUTO;
  if (select(24, 3, 2) != expected) return 21;
  options.application_precision_budget = {1e-5, 1e-4, 3e-5};
  // Public defaults do not qualify strict mixed-gradient admission.
  options.energy_tolerance = 1e-9;
  options.density_tolerance = 1e-5;
  if (select(24, 3, 2)) return 35;
  // This fixture tests the separately qualified strict-control route.
  options.energy_tolerance = 1e-10;
  options.density_tolerance = 1e-8;
  if (select(24, 3, 2) != expected) return 22;

  for (const unsigned spin : {1U, 2U}) {
    NativeKsExecutionPlan wb97mv;
    wb97mv.spin_channels = spin;
    wb97mv.functional = dft::semilocal_family_code(dft::SemilocalFamily::Wb97mv);
    wb97mv.domain = 3;
    wb97mv.semilocal_family = dft::SemilocalFamily::Wb97mv;
    wb97mv.range_exchange = wb97mv.nonlocal_correlation = true;
    wb97mv.short_range_exchange = 0.15;
    wb97mv.long_range_exchange = 1.0;
    wb97mv.range_omega = 0.3;
    wb97mv.nonlocal_parameters = {
        .variant = dft::nlc::Vv10Variant::vv10, .b = 6.0, .c = 0.01, .coefficient = 1.0};
    scf::ScfOptions strict_fp64;
    strict_fp64.precision_mode = GENERATIVEQC_PRECISION_FP64;
    strict_fp64.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_NONE;
    strict_fp64.xc_execution_schedule = scf::ScfOptions::XcExecutionSchedule::DeviceFused;
    strict_fp64.resolved_fock_build.emplace();
    auto& direct = *strict_fp64.resolved_fock_build;
    direct.backend = scf::FockBackend::Cuda;
    direct.spec.derivative_order = 0;
    direct.spec.spin = spin == 1 ? scf::FockSpin::Restricted : scf::FockSpin::Unrestricted;
    direct.spec.coulomb = {true, 1.0, scf::FockOperator::FullRange, 0.0,
                           scf::FockApproximation::Exact};
    direct.spec.exchange = {true, spin == 1 ? -0.075 : -0.15, scf::FockOperator::FullRange,
                            0.0, scf::FockApproximation::Exact};
    auto choose = [&](const NativeKsExecutionPlan& method, const scf::ScfOptions& controls,
                      bool all_electron = true, unsigned angular = 3,
                      std::optional<core::BasisRepresentation> layout = core::kSphericalBasis) {
      return native_cuda_stationary_binding(method, controls, grid, all_electron, angular,
                                             58, 3, false, layout);
    };
    const auto* exact = spin == 1 ? &dft::native_stationary_profile_wb97mv_rks()
                                  : &dft::native_stationary_profile_wb97mv_uks();
    if (choose(wb97mv, strict_fp64) != exact || choose(wb97mv, strict_fp64, true, 2) != exact ||
        choose(wb97mv, strict_fp64, true, 3, core::kCartesianBasis) != exact ||
        choose(wb97mv, strict_fp64, true, 3, std::nullopt) != exact)
      return 30;
    if (choose(wb97mv, strict_fp64, true, 4) || choose(wb97mv, strict_fp64, false)) return 31;
    auto auto_fp64 = strict_fp64;
    auto_fp64.precision_mode = GENERATIVEQC_PRECISION_AUTO;
    if (choose(wb97mv, auto_fp64) != exact) return 32;
    auto unsupported = strict_fp64;
    unsupported.xc_execution_schedule = scf::ScfOptions::XcExecutionSchedule::HostUnfused;
    if (choose(wb97mv, unsupported)) return 33;
    auto different_model = wb97mv;
    different_model.range_omega = 0.31;
    if (choose(different_model, strict_fp64)) return 34;
    different_model = wb97mv;
    different_model.density_fitted_range_exchange = true;
    if (choose(different_model, strict_fp64)) return 35;
  }

  // Compiled user expressions admit Direct and CUDA DF-J Cartesian/spherical
  // through f for both spins, while keeping ECP, non-FP64, l>3, and named
  // automatic programs excluded.
  for (const unsigned spin : {1U, 2U}) {
    NativeKsExecutionPlan user_plan;
    user_plan.spin_channels = spin;
    user_plan.functional = 0x58435531U;
    user_plan.domain = 6U;
    user_plan.automatic_program = true;
    user_plan.user_point = true;
    auto user_binding = std::make_shared<dft::CudaStationaryBinding>();
    user_binding->profile = "user-expression";
    user_binding->spin_blocks = spin;
    user_binding->model = {user_plan.functional, user_plan.domain, spin, 3, 1.0, 1.0, 0.0};
    user_plan.user_stationary = user_binding;

    scf::ScfOptions user_options;
    user_options.precision_mode = GENERATIVEQC_PRECISION_FP64;
    user_options.xc_execution_schedule = scf::ScfOptions::XcExecutionSchedule::DeviceFused;
    user_options.resolved_fock_build.emplace();
    auto& user_fock = *user_options.resolved_fock_build;
    user_fock.backend = scf::FockBackend::Cuda;
    user_fock.schedule = scf::FockSchedule::CudaIndependent;
    user_fock.spec.derivative_order = 0;
    user_fock.spec.spin = spin == 1 ? scf::FockSpin::Restricted : scf::FockSpin::Unrestricted;
    user_fock.spec.coulomb.present = true;
    user_fock.spec.coulomb.coefficient = 1.0;
    user_fock.spec.coulomb.approximation = scf::FockApproximation::Exact;
    user_fock.spec.exchange.present = false;
    dft::GridSpec user_grid;

    const auto select_user = [&](bool all_electron, std::size_t angular,
                                 core::BasisRepresentation rep) {
      return native_cuda_stationary_binding(user_plan, user_options, user_grid, all_electron,
                                            angular, 24, 2, false, rep);
    };
    if (select_user(true, 2, core::kCartesianBasis) != user_binding.get()) return 40;
    if (select_user(true, 3, core::kCartesianBasis) != user_binding.get()) return 41;
    if (select_user(true, 2, core::kSphericalBasis) != user_binding.get()) return 42;
    if (select_user(true, 3, core::kSphericalBasis) != user_binding.get()) return 43;
    if (select_user(true, 4, core::kSphericalBasis)) return 44;
    if (select_user(false, 1, core::kSphericalBasis)) return 45;

    user_options.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_CUDA;
    user_fock.spec.coulomb.approximation = scf::FockApproximation::DensityFitted;
    if (select_user(true, 3, core::kCartesianBasis) != user_binding.get()) return 46;
    if (select_user(true, 3, core::kSphericalBasis) != user_binding.get()) return 47;
    if (select_user(true, 4, core::kSphericalBasis)) return 48;
    if (select_user(false, 1, core::kCartesianBasis)) return 49;
    user_grid.partition_iterations = 2;
    if (select_user(true, 1, core::kSphericalBasis)) return 50;
    user_grid.partition_iterations = 3;
    user_options.precision_mode = GENERATIVEQC_PRECISION_AUTO;
    if (select_user(true, 1, core::kSphericalBasis)) return 51;
  }
}
"""
    )
    executable = native_cxx.build_executable(
        [source],
        tmp_path / "graph_admission",
        compile_args=(
            "-std=c++20",
            f"-I{tmp_path}",
            f"-I{ROOT / 'src'}",
            f"-I{ROOT / 'include'}",
        ),
    )
    subprocess.run([str(executable)], check=True, timeout=10)


def test_native_controller_qualification_fixture_compiles(
    tmp_path: Path, native_cxx: NativeCxx
) -> None:
    """Compile the real controller qualification body without executing CUDA."""
    fixture = (
        ROOT / "tests/native/test_native_stationary_cuda_binding.cpp"
    ).read_text()
    preamble = fixture[
        fixture.index("#include <algorithm>") : fixture.index("/** These transport/")
    ]
    controller = fixture[
        fixture.index("void controller_admission(") : fixture.index("\nint main(")
    ]
    source = tmp_path / "controller_fixture.cpp"
    source.write_text(preamble + controller)
    native_cxx.compile_object(
        source,
        tmp_path / "controller_fixture.o",
        args=("-std=c++20", f"-I{ROOT / 'src'}", f"-I{ROOT / 'include'}"),
    )
