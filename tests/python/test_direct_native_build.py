"""Check actual CUDA build graphs for native direct ownership and portability."""

import os
import subprocess
import typing
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "architectures,enabled,linked,global_link",
    [
        ("80-real", "ON", True, "OFF"),
        ("80", "ON", True, "OFF"),
        ("120-real", "ON", True, "OFF"),
        ("120-virtual", "ON", True, "OFF"),
        ("120", "ON", True, "OFF"),
        ("120-real", "OFF", False, "OFF"),
        ("120", "ON", True, "ON"),
    ],
)
def test_direct_device_link_preserves_architecture_request(
    tmp_path: typing.Any,
    architectures: typing.Any,
    enabled: typing.Any,
    linked: typing.Any,
    global_link: typing.Any,
) -> None:
    """Keep architecture intent and the angular-force compilation boundary."""
    nvcc = os.environ.get("GENERATIVEQC_NVCC")
    if nvcc is None:
        pytest.skip("set GENERATIVEQC_NVCC to inspect native CUDA build graphs")
    root = Path(__file__).resolve().parents[2]
    subprocess.run(
        [
            "cmake",
            "-S",
            str(root),
            "-B",
            str(tmp_path),
            "-G",
            "Ninja",
            "-DGENERATIVEQC_ENABLE_CUDA=ON",
            "-DGENERATIVEQC_ENABLE_AOT_SHELLS=OFF",
            "-DGENERATIVEQC_COMPILER_CACHE=off",
            f"-DGENERATIVEQC_CUDA_SEPARABLE_COMPILATION={global_link}",
            f"-DCMAKE_CUDA_COMPILER={nvcc}",
            f"-DCMAKE_CUDA_ARCHITECTURES={architectures}",
            f"-DGENERATIVEQC_CUDA_DIRECT_DEVICE_LINK={enabled}",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    def command(target: typing.Any) -> typing.Any:
        return subprocess.check_output(
            ["ninja", "-C", str(tmp_path), "-t", "commands", target], text=True
        ).splitlines()[-1]

    owner = "generativeqc_direct_native" if linked else "generativeqc"
    direct = command(f"CMakeFiles/{owner}.dir/src/scf/cuda/direct_reference_force.cu.o")
    assert ("-rdc=true" in direct) == linked
    architecture = architectures.split("-")[0]
    if architectures.endswith("-real"):
        assert f"code=[sm_{architecture}]" in direct
    elif architectures.endswith("-virtual"):
        assert f"code=[compute_{architecture}]" in direct
    else:
        assert f"code=[compute_{architecture},sm_{architecture}]" in direct
    assert ("--disable-optimizer-constants" in direct) == linked
    # A direct archive must not drag an unrelated SCF kernel into device linking.
    assert (
        "-rdc=true"
        in command("CMakeFiles/generativeqc.dir/src/scf/cuda/scf_state_kernels.cu.o")
    ) == (global_link == "ON")
    assert "-rdc=true" not in command(
        "CMakeFiles/generativeqc_direct_angular_force.dir/"
        "src/scf/cuda/direct_angular_force.cu.o"
    )
    for af_part in ("combined_u", "separate_r", "separate_u"):
        assert "-rdc=true" not in command(
            "CMakeFiles/generativeqc_direct_angular_force.dir/"
            f"generated/direct_angular_force_{af_part}.cu.o"
        )
    # DF source value/derivative kernels stay partitioned into two disjoint TUs
    # on NVIDIA hosts, and generated_grid_policy.cu compiles once as a shared
    # OBJECT library rather than per-consumer.
    df_value_cmd = command(
        "CMakeFiles/generativeqc.dir/src/scf/cuda/df_source_kernels.cu.o"
    )
    df_deriv_cmd = command(
        "CMakeFiles/generativeqc.dir/generated/df_source_derivatives_kernels.cu.o"
    )
    assert "GENERATIVEQC_DF_SOURCE_PART_VALUE=1" in df_value_cmd
    assert "df_source_derivatives_kernels.cu" in df_deriv_cmd
    assert (
        "#define GENERATIVEQC_DF_SOURCE_PART_DERIVATIVE 1"
        in (tmp_path / "generated/df_source_derivatives_kernels.cu").read_text()
    )
    assert "-rdc=true" not in command(
        "CMakeFiles/generativeqc_grid_policy_cuda.dir/"
        "generated/generated_grid_policy.cu.o"
    )
    # Pruned host archives must not serialize downstream object compilation
    # inside generativeqc via a utility *_host_artifact barrier.
    build_ninja = (tmp_path / "build.ninja").read_text()
    order_lines = [
        line
        for line in build_ninja.splitlines()
        if line.startswith("build cmake_object_order_depends_target_generativeqc:")
    ]
    assert order_lines
    for line in order_lines:
        assert "_host_artifact" not in line
        assert "cuda-host/" not in line
    host = command("CMakeFiles/generativeqc.dir/src/scf/cuda_rhf.cpp.o")
    assert nvcc not in host
    assert "-rdc=true" not in host
    if architectures.endswith("-virtual"):
        assert "GENERATIVEQC_CUDA_PROFILE_ARCHITECTURE" not in host
    else:
        assert f"GENERATIVEQC_CUDA_PROFILE_ARCHITECTURE={architecture}" in host
    force_sources = (
        "direct_force_class_domains",
        "direct_bounded_fallback",
        "direct_jk_kernels",
    )
    partitioned_generated = (
        "direct_force_fallback_kernels",
        "direct_bounded_range_force_kernels",
        "direct_bounded_angular_force_full_sources_kernels",
        "direct_bounded_angular_force_full_kernels",
        "direct_bounded_angular_force_long_kernels",
        "direct_bounded_fock_kernels",
        "direct_jk_materialized_fp64_kernels",
        "direct_jk_materialized_mixed_kernels",
        "direct_jk_canonical_fp64_kernels",
        "direct_jk_canonical_rsh_kernels",
        "direct_jk_canonical_mixed_kernels",
        "direct_jk_derivatives_kernels",
        "direct_jk_core_kernels",
    )
    if linked:
        for generated_tu in partitioned_generated:
            tu_cmd = command(
                f"CMakeFiles/generativeqc_direct_native.dir/generated/{generated_tu}.cu.o"
            )
            assert "-rdc=true" in tu_cmd
        targets = subprocess.check_output(
            ["ninja", "-C", str(tmp_path), "-t", "targets", "all"], text=True
        ).splitlines()
        for source in force_sources:
            assert not any(
                target.startswith(f"CMakeFiles/{owner}.dir/src/scf/cuda/{source}.cu.o:")
                for target in targets
            )
    else:
        for source in force_sources:
            force = command(f"CMakeFiles/{owner}.dir/src/scf/cuda/{source}.cu.o")
            assert "-rdc=true" not in force
