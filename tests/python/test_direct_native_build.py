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
