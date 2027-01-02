"""Production selection, runtime ownership, and generated-registry codegen tests.

Moved behavior-neutrally from the legacy codegen compatibility suite for #489.
"""

from __future__ import annotations

import sys

from codegen_test_support import (
    CAPABILITY_STREAMING_FOCK,
    FUSED_SHELL_SPEC_BY_NAME,
    REPOSITORY_ROOT,
    AlgebraPlacement,
    KernelConsumer,
    PairStorage,
    Path,
    _direct_cuda_source,
    _partition_production_selections,
    build_capability_report,
    emit_low_order_weighted_header,
    emit_registry_header,
    load_production_fock_manifest,
    load_production_kernel_selections,
    load_production_manifest,
    pytest,
    subprocess,
    typing,
    write_production_bundle,
)
from generativeqc_compiler.integral.capabilities import (
    CAPABILITY_SHARED_RYS_WEIGHTED_Z_FOCK,
)

if typing.TYPE_CHECKING:
    from conftest import NativeCxx


def test_production_manifest_drives_generated_registry_and_shards(
    tmp_path: Path,
) -> None:
    """Keep machine CUDA out of Git while retaining deterministic builds."""

    manifest = (
        REPOSITORY_ROOT
        / "python"
        / "generativeqc_compiler"
        / "integral"
        / "production_shell_classes.json"
    )
    specifications = load_production_manifest(manifest)
    fock_specifications = load_production_fock_manifest(manifest)
    assert tuple(spec.name for spec in specifications) == (
        "ssss",
        "dppp",
        "dpdp",
        "dddp",
        "dddd",
        "dpss",
        "dsds",
        "ddss",
        "ddpp",
        "ddds",
        "dpds",
        "ddps",
        "fpps",
        "ppps",
        "dpps",
        "dsps",
        "dspp",
        "pppp",
        "psps",
        "ppss",
        "dsss",
    )
    assert tuple(
        spec.name for spec in fock_specifications if max(spec.angular) <= 2
    ) == (
        "ssss",
        "psss",
        "dppp",
        "dpdp",
        "dddp",
        "dddd",
        "dpss",
        "dsds",
        "ddss",
        "ddpp",
        "ddds",
        "dpds",
        "ddps",
        "ppps",
        "dpps",
        "dsps",
        "dspp",
        "pppp",
        "psps",
        "ppss",
        "dsss",
    )
    selections = load_production_kernel_selections(manifest, "sm_120")
    assert tuple(
        selection.spec.name
        for selection in selections
        if KernelConsumer.FORCE in selection.consumers
    ) == tuple(spec.name for spec in specifications)
    assert all(selection.architecture == "sm_120" for selection in selections)
    assert all(
        selection.schedule.algebra_placement == AlgebraPlacement.MATERIALIZED_CSE
        for selection in selections
    )
    canonical_spd = {
        "ssss",
        "psss",
        "psps",
        "ppss",
        "ppps",
        "pppp",
        "dsss",
        "dsps",
        "dspp",
        "dsds",
        "dpss",
        "dpps",
        "dppp",
        "dpds",
        "dpdp",
        "ddss",
        "ddps",
        "ddpp",
        "ddds",
        "dddp",
        "dddd",
    }
    generated_force = {
        selection.spec.name
        for selection in selections
        if KernelConsumer.FORCE in selection.consumers
    }
    # psss force reuses the exact bounded scheduler; every other canonical
    # s/p/d class has a production-selected generated force consumer.
    assert (generated_force | {"psss"}) & canonical_spd == canonical_spd
    shards = _partition_production_selections(selections, shard_count=8)
    shard_by_name = {
        selection.spec.name: shard_index
        for shard_index, shard in enumerate(shards)
        for selection in shard
    }
    # Removing a manifest entry must not invalidate unrelated source shards.
    without_dppp = _partition_production_selections(
        tuple(selection for selection in selections if selection.spec.name != "dppp"),
        shard_count=8,
    )
    assert {
        selection.spec.name: shard_index
        for shard_index, shard in enumerate(without_dppp)
        for selection in shard
    } == {
        name: shard_index
        for name, shard_index in shard_by_name.items()
        if name != "dppp"
    }
    assert {
        selection.spec.name: selection.schedule.pair_storage for selection in selections
    } == {
        spec.name: (
            PairStorage.RECOMPUTED
            if spec.name in ("dddp", "dddd", "ddds")
            or (max(spec.angular) == 3 and spec.name != "fpps")
            else PairStorage.MATERIALIZED
        )
        for spec in (selection.spec for selection in selections)
    }
    assert tuple(selection.consumers for selection in selections) == tuple(
        (KernelConsumer.FOCK,)
        if selection.spec not in specifications
        else (
            (KernelConsumer.FORCE,)
            if selection.spec.name == "fpps"
            else (KernelConsumer.FOCK, KernelConsumer.FORCE)
        )
        for selection in selections
    )
    first_directory = tmp_path / "first"
    second_directory = tmp_path / "second"
    first = write_production_bundle(manifest, first_directory, shard_count=4)
    second = write_production_bundle(manifest, second_directory, shard_count=4)
    assert [path.name for path in first] == [path.name for path in second]
    for first_path, second_path in zip(first, second, strict=True):
        assert first_path.read_bytes() == second_path.read_bytes()
        assert b"\0" not in first_path.read_bytes()
    header = emit_registry_header(selections)
    assert '{"dppp", 12U, 5U, 128U, 3U, 162U}' in header
    assert '{"dpds", 13U, 5U, 256U, 3U, 108U}' in header
    assert '{"ddps", 16U, 5U, 256U, 3U, 108U}' in header
    assert '{"ppps", 4U, 3U, 256U, 3U, 27U}' in header
    assert '{"dsps", 7U, 3U, 32U, 3U, 18U}' in header
    assert '{"dpdp", 14U, 6U, 256U, 3U, 324U}' in header
    assert '{"dddp", 19U, 7U, 256U, 3U, 648U}' in header
    assert '{"dddd", 20U, 8U, 256U, 3U, 1296U}' in header
    assert '{"dpss", 10U, 3U, 32U, 3U, 18U}' in header
    assert '{"dsds", 9U, 4U, 64U, 3U, 36U}' in header
    assert '{"ddss", 15U, 4U, 64U, 3U, 36U}' in header
    assert '{"ddpp", 17U, 6U, 256U, 3U, 324U}' in header
    assert '{"ddds", 18U, 6U, 224U, 3U, 216U}' in header
    assert '{"dspp", 8U, 4U, 128U, 3U, 54U}' in header
    assert '{"dpps", 11U, 4U, 128U, 3U, 54U}' in header
    assert '{"pppp", 5U, 4U, 128U, 3U, 81U}' in header
    assert '{"psps", 2U, 2U, 32U, 3U, 9U}' in header
    assert '{"ppss", 3U, 2U, 32U, 3U, 9U}' in header
    assert '{"dsss", 6U, 2U, 32U, 3U, 6U}' in header
    assert "GENERATIVEQC_AOT_SHELL_CLASSES" in header
    assert "GENERATIVEQC_AOT_FOCK_SHELL_CLASSES" in header
    shards = "\n".join(
        path.read_text(encoding="utf-8") for path in first if "shard" in path.name
    )
    assert "offsetof(GeneratedDpppShellTask, shell_pair)" in shards
    assert "offsetof(GeneratedDpppPrimitivePairData, product_center)" in shards
    assert "const std::uint32_t* task_offset" in header
    generated_sources = [path.read_text(encoding="utf-8") for path in first]
    assert any("*task_offset + task_index" in source for source in generated_sources)
    assert any(
        "worker_blocks, tasks, task_offset" in source for source in generated_sources
    )


def test_bounded_force_keeps_fock_only_classes_out_of_force_dispatch(
    tmp_path: Path, native_cxx: NativeCxx
) -> None:
    """Execute coverage partitioning with independent Fock/force inventories."""
    import subprocess

    source = _direct_cuda_source()
    begin = source.index(
        "const std::uint64_t explicit_generated_force_shell_class_mask"
    )
    end = source.index("// Only an explicit bounded-force ownership contract", begin)
    masks = source[begin:end]
    probe = tmp_path / "bounded-force-inventory.cpp"
    probe.write_text(
        r"""
#include <cstdint>
#include <initializer_list>
namespace generated {
std::uint64_t force_mask, fock_mask;
std::uint64_t enabled_shell_class_mask() { return force_mask; }
std::uint64_t enabled_fock_shell_class_mask() { return fock_mask; }
}
int main() {
  constexpr std::uint64_t ssss_shell_class_mask = 1, kDdddShellClassMask = 128;
  constexpr unsigned kPsssShellClass = 1;
  constexpr std::uint64_t kBoundedNativePagedForceShellClassMask = 14;
  constexpr std::uint64_t kStreamingFockShellClassMask = 254;
  constexpr std::uint64_t kBoundedForceSignatureShellClassMask = 126;
  constexpr unsigned kResidentPsssMaximumBraPrimitivePairs = 32;
  for (unsigned fock = 0; fock < 256; ++fock)
  for (unsigned force = 0; force < 256; ++force)
  for (bool bounded_direct_streaming : {false, true})
  for (bool resident : {false, true}) {
    generated::force_mask = force;
    generated::fock_mask = fock;
    const std::uint64_t host_present_shell_class_mask = 255;
    const bool bounded_direct_count_diagnostic = false;
    struct { unsigned resident_psss_task_count, resident_psss_bra_primitive_pairs; }
      plan{resident ? 1U : 0U, 1U};
    // Exercise inventory partitioning with the angular crossover disabled.
    const std::uint64_t available_generated_force_mask =
        generated::enabled_shell_class_mask() & host_present_shell_class_mask &
        ~ssss_shell_class_mask;
    const bool small_work_angular_force = false;
"""
        + masks
        + r"""
    const std::uint64_t explicit_force = force & ~std::uint64_t{1};
    const std::uint64_t resident_force = bounded_direct_streaming && resident ? 2 : 0;
    const std::uint64_t native_force =
        bounded_direct_streaming ? (fock & 128U & ~explicit_force) : 0;
    const std::uint64_t paged_force =
        bounded_direct_streaming ? (14U & ~explicit_force & ~resident_force) : 0;
    const std::uint64_t expected_covered =
        explicit_force | native_force | paged_force | resident_force;
    if (generated_shell_class_mask != explicit_force) return 1;
    if (native_streaming_force_shell_class_mask != native_force) return 2;
    if (bounded_native_paged_force_shell_class_mask != paged_force) return 3;
    if (covered_force_shell_class_mask != expected_covered) return 4;
    if (uncovered_force_shell_class_mask != (255U & ~expected_covered)) return 5;
  }
}
"""
    )
    executable = native_cxx.build_executable(
        [probe],
        tmp_path / "bounded-force-inventory",
        compile_args=["-std=c++17", "-O2"],
    )
    subprocess.run([executable], check=True, timeout=30)


def test_ssss_force_codegen_emits_only_independent_gradient_roots(
    tmp_path: Path, native_cxx: NativeCxx
) -> None:
    """Execute the three-center adapter with unused geometry poisoned, not suffix text."""
    import subprocess

    from _cpp_source_support import cpp_function_definition, cpp_record_definition

    generated = emit_low_order_weighted_header(inline_single_use=True)
    source = tmp_path / "ssss-independent.cpp"
    source.write_text(
        "#include <cassert>\n#include <cmath>\n#include <limits>\n"
        "#define __device__\n#define __forceinline__ inline\n"
        + cpp_record_definition(generated, "Geometry")
        + ";\n"
        + cpp_record_definition(generated, "IndependentGradient")
        + ";\n"
        + cpp_function_definition(generated, "ssss_force")
        + r"""
int main() {
  static_assert(sizeof(IndependentGradient) == 9 * sizeof(double));
  Geometry geometry{};
  const double poison = std::numeric_limits<double>::quiet_NaN();
  geometry.inverse_two_p = geometry.inverse_two_q = poison;
  geometry.rho = 0.7;
  geometry.prefactor = -0.4;
  geometry.boys[0] = 0.8;
  geometry.boys[1] = 0.2;
  for (unsigned order = 2; order < 14; ++order) geometry.boys[order] = poison;
  const double scales[] = {0.25, 0.75, 0.6};
  for (unsigned center = 0; center < 4; ++center)
    for (unsigned axis = 0; axis < 3; ++axis) {
      geometry.shifts[center][axis] = poison;
      geometry.decay[center][axis] = center == 3 ? poison : 0.11 * (center + 1) - 0.07 * axis;
    }
  for (unsigned center = 0; center < 3; ++center) geometry.product_scales[center] = scales[center];
  geometry.product_scales[3] = poison;
  for (unsigned axis = 0; axis < 3; ++axis) geometry.difference[axis] = 0.3 - 0.2 * axis;
  const double weights[] = {-0.7};
  const auto actual = ssss_force(geometry, weights);
  for (unsigned center = 0; center < 3; ++center)
    for (unsigned axis = 0; axis < 3; ++axis) {
      const double sign = center < 2 ? 1.0 : -1.0;
      const double expected = weights[0] * geometry.prefactor * (
          geometry.decay[center][axis] * geometry.boys[0]
          - 2.0 * geometry.rho * sign * scales[center] * geometry.difference[axis] * geometry.boys[1]);
      assert(std::isfinite(actual.center[center][axis]));
      assert(std::abs(actual.center[center][axis] - expected) < 3e-15);
    }
}
"""
    )
    executable = native_cxx.build_executable(
        [source],
        tmp_path / "ssss-independent",
        compile_args=["-std=c++17", "-O2", "-ffp-contract=off"],
    )
    subprocess.run([executable], check=True, timeout=10)


def test_production_codegen_cmake_tracks_transitive_generator_inputs(
    tmp_path: typing.Any,
) -> None:
    """Regenerate production CUDA whenever shared compiler stages change."""

    # Dynamic dependencies exist only after the generator has run. Exercise the
    # real CPU-configurable pilot, then inspect its emitted depfile rather than
    # requiring the retired all-compiler glob in Ninja's pre-build graph.
    subprocess.run(
        [
            "cmake",
            "-S",
            str(REPOSITORY_ROOT),
            "-B",
            str(tmp_path),
            "-G",
            "Ninja",
            "-DGENERATIVEQC_ENABLE_CUDA=OFF",
            "-DGENERATIVEQC_BUILD_TESTS=OFF",
            f"-DPython3_EXECUTABLE={sys.executable}",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    output = "generated/shell_kernels/eri_psss_x_gradient.cuh"
    subprocess.run(
        ["cmake", "--build", str(tmp_path), "--target", output],
        check=True,
        capture_output=True,
        text=True,
    )
    dependencies = (tmp_path / f"{output}.d").read_text(encoding="utf-8")
    for dependency in (
        "python/generativeqc_compiler/integral/blocks.py",
        "python/generativeqc_compiler/integral/cache.py",
        "python/generativeqc_compiler/integral/cuda.py",
        "python/generativeqc_compiler/integral/capabilities.py",
        "python/generativeqc_compiler/integral/lowering/dispatch.py",
        "python/generativeqc_compiler/integral/expr.py",
        "python/generativeqc_compiler/integral/fused_schedule.py",
        "python/generativeqc_compiler/integral/ir.py",
        "python/generativeqc_compiler/integral/ir_serialization.py",
        "python/generativeqc_compiler/integral/production_profile.py",
        "python/generativeqc_compiler/integral/production_contracts.py",
        "python/generativeqc_compiler/integral/rys.py",
        "python/generativeqc_compiler/integral/_rys_table_store.py",
        "python/generativeqc_compiler/integral/_rys_tables.json",
        "python/generativeqc_compiler/integral/rys3_data.py",
        "python/generativeqc_compiler/integral/rys5_data.py",
        "python/generativeqc_compiler/integral/shell_class.py",
        "python/generativeqc_compiler/integral/shell_signature.py",
        "python/generativeqc_compiler/integral/shell_spec.py",
    ):
        assert dependency in dependencies
    # Production AOT uses the same depfile-enabled registration while retaining
    # its explicit non-Python manifest dependency. Unrelated compiler stages must
    # not be reintroduced as unconditional dependencies.
    assert "python/generativeqc_compiler/tensor/layout.py" not in dependencies
    cuda = (REPOSITORY_ROOT / "cmake/GenerativeQCCuda.cmake").read_text(
        encoding="utf-8"
    )
    production = cuda.split("generativeqc_register_generated_sources(", 1)[1]
    production_dependencies = production.split("DEPENDS", 1)[1].split("ARGS", 1)[0]
    assert "${GENERATIVEQC_AOT_SHELL_MANIFEST}" in production_dependencies
    assert "${GENERATIVEQC_SCIENTIFIC_COMPILER_INPUTS}" not in production_dependencies


def test_cuda_target_request_is_resolved_before_language_enablement() -> None:
    """Do not let CMake/NVCC invent a compiler-default CUDA target."""

    cmake = (REPOSITORY_ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    cuda_block = cmake.split("if(GENERATIVEQC_ENABLE_CUDA)", 1)[1].split(
        "# Scoped GenerativeQC-owned GFN2 CPU runtime", 1
    )[0]
    target_error = cuda_block.index("CUDA target architecture is required")
    target_assignment = cuda_block.index(
        "set(CMAKE_CUDA_ARCHITECTURES ${_generativeqc_cuda_requested_architectures})"
    )
    language_enable = cuda_block.index("enable_language(CUDA)")
    assert target_error < target_assignment < language_enable
    assert "GENERATIVEQC_CUDA_COMPILE_ARCHITECTURES" in cuda_block[:language_enable]
    assert "GENERATIVEQC_CUDA_ARCHITECTURES" in cuda_block[:language_enable]
    assert "DEFINED CMAKE_CUDA_ARCHITECTURES" in cuda_block[:language_enable]
    assert "DEFINED ENV{CUDAARCHS}" in cuda_block[:language_enable]
    assert "set(CMAKE_CUDA_ARCHITECTURES 120)" not in cuda_block


def test_codegen_capability_report_covers_catalog_and_manifest() -> None:
    """Report structural backend reasons for all 55 canonical shell classes."""

    manifest = (
        REPOSITORY_ROOT
        / "python"
        / "generativeqc_compiler"
        / "integral"
        / "production_shell_classes.json"
    )
    report = build_capability_report(
        architecture="sm_120",
        manifest=manifest,
    )
    assert report["total_shell_classes"] == 55
    assert report["generic_fused_supported"] == 55
    assert report["backend"] == {
        "name": "cuda",
        "architecture": "sm_120",
        "compute_capability": "12.0",
        "generator_abi": 1,
        "schedule_source": "schedule_candidates",
        "emitter_validation": "emit_shell_class_fused_cuda",
    }
    assert report["recurrence_supported"] == {
        "subset_wick": 55,
        "rys2": 4,
        "rys3": 11,
        "rys4": 16,
        "rys5": 14,
    }
    assert report["force_derivative_supported"] == {"1": 55, "2": 0}
    rows = {row["shell_class"]: row for row in report["shell_classes"]}
    assert rows["psss"]["recurrences"]["rys2"]["supported"] is True
    assert rows["dppp"]["recurrences"]["rys4"]["supported"] is True
    assert rows["dppp"]["recurrences"]["rys3"]["supported"] is False
    assert rows["dppp"]["force_derivative_orders"]["1"]["supported"] is True
    second_force = rows["dppp"]["force_derivative_orders"]["2"]
    assert second_force["supported"] is False
    assert "order-one derivatives" in second_force["reasons"][0]
    assert rows["fsps"]["production"]["force"] is False
    assert rows["fsps"]["production"]["fock"] is True
    assert rows["fsps"]["production"]["status"] == "manifest_selected"
    assert rows["fddp"]["production"]["fock"] is False
    assert rows["fddp"]["production"]["status"] == "manifest_gap"
    assert (
        rows["fddp"]["production"]["promotion_gate"]
        == "real_molecular_endpoint_and_resource_gates"
    )
    assert rows["dpps"]["production"]["force"] is True
    assert rows["dpps"]["production"]["status"] == "manifest_selected"
    assert CAPABILITY_STREAMING_FOCK in rows["dpps"]["production"]["capabilities"]


@pytest.mark.parametrize(
    ("architecture", "weighted_z_enabled"), (("sm_90", True), ("sm_120", False))
)
def test_capability_report_distinguishes_declared_and_enabled_companions(
    architecture: str, weighted_z_enabled: bool
) -> None:
    """Report the same portable declarations with target-specific enablement."""
    names = ("dppp", "pppp", "fddp")
    report = build_capability_report(
        architecture=architecture,
        manifest=REPOSITORY_ROOT
        / "python/generativeqc_compiler/integral/production_shell_classes.json",
        profile="portable_cuda",
        specifications=(FUSED_SHELL_SPEC_BY_NAME[name] for name in names),
    )
    rows = {row["shell_class"]: row["production"] for row in report["shell_classes"]}
    for name in ("dppp", "pppp"):
        assert CAPABILITY_SHARED_RYS_WEIGHTED_Z_FOCK in rows[name]["capabilities"]
        enabled = rows[name]["enabled_capabilities"]
        assert (CAPABILITY_SHARED_RYS_WEIGHTED_Z_FOCK in enabled) is weighted_z_enabled
        assert CAPABILITY_STREAMING_FOCK in enabled
    assert rows["fddp"]["status"] == "manifest_gap"
    assert rows["fddp"]["capabilities"] == rows["fddp"]["enabled_capabilities"] == []
