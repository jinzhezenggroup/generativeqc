"""Exercise native automatic tiling without requiring a CUDA device."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from conftest import NativeCxx


def test_automatic_tile_preserves_overrides_and_resource_fallbacks(
    tmp_path: Path, required_native_cxx: NativeCxx
) -> None:
    """Exercise ordinary semilocal, compact fitted GGA and bounded defaults."""
    unit = tmp_path / "tiles.cpp"
    unit.write_text(
        r"""
#include <iostream>
#include "dft/ks_tile_policy.hpp"
int main() {
  std::size_t requested, nao, points;
  bool qualified, unconstrained, nonlocal, fitted, pure_gga;
  int major, ratio;
  while (std::cin >> requested >> qualified >> unconstrained >> nao >> points
                 >> nonlocal >> major >> ratio >> fitted >> pure_gga)
    std::cout << generativeqc::dft::automatic_ks_scf_tile(
        requested, qualified, unconstrained, nao, points, nonlocal, major, ratio,
        fitted, pure_gga) << '\n';
}
"""
    )
    exe = required_native_cxx.build_executable(
        [unit],
        tmp_path / "tiles",
        compile_args=(
            "-std=c++20",
            "-I" + str(Path(__file__).resolve().parents[2] / "src"),
        ),
    )
    eligible = (0, 1, 1, 768, 1 << 20, 0, 8, 2)
    cases = [(eligible, 1024)]
    # Explicit requests have priority even in an otherwise ineligible domain.
    for tile in (1, 31, 256, 512, 4096):
        cases.append(((tile, 0, 0, 1, 1, 0, 0, 0), tile))
    for index, value, expected in (
        (1, 0, 1024),
        (2, 0, 256),
        (3, 511, 1024),
        (4, (1 << 19) - 1, 1024),
        (5, 1, 512),
        (6, 7, 1024),
        (6, 0, 1024),
        (7, 0, 1024),
        (7, 64, 1024),
    ):
        row = list(eligible)
        row[index] = value
        cases.append((tuple(row), expected))
    cases.extend(
        [
            ((0, 1, 1, 512, 1 << 19, 0, 9, 2), 1024),
            ((0, 0, 1, 1, 1, 0, 12, 64), 1024),
            ((0, 0, 0, 768, 1 << 20, 0, 12, 64), 256),
            ((0, 1, 1, 768, 1 << 20, 1, 12, 64), 256),
            ((0, 0, 1, 768, 1 << 20, 1, 8, 2), 256),
            # Small qualified nonlocal owners on full-rate FP64 devices.
            ((0, 1, 1, 511, 1 << 20, 1, 8, 2), 1024),
        ]
    )
    cases = [((*row, 1, 0), expected) for row, expected in cases]
    compact = (0, 1, 1, 256, 1 << 19, 0, 9, 2, 1, 1)
    cases.append((compact, 2048))
    for index, value, expected in (
        (0, 512, 512),
        (1, 0, 1024),
        (2, 0, 256),
        (3, 257, 1024),
        (4, (1 << 19) - 1, 1024),
        (6, 7, 1024),
        (7, 64, 1024),
        (8, 0, 1024),
        (9, 0, 1024),
    ):
        row = list(compact)
        row[index] = value
        cases.append((tuple(row), expected))
    result = subprocess.run(
        [str(exe)],
        input="".join(" ".join(map(str, row)) + "\n" for row, _ in cases),
        text=True,
        capture_output=True,
        check=True,
        timeout=15,
    )
    assert list(map(int, result.stdout.split())) == [expected for _, expected in cases]


def test_force_tile_has_independent_capability_and_no_atom_ceiling(
    tmp_path: Path, required_native_cxx: NativeCxx
) -> None:
    """Resource-limited owners keep the bounded tile, including above 128 atoms."""
    unit = tmp_path / "force_tiles.cpp"
    unit.write_text(
        r"""
#include <iostream>
#include "dft/ks_tile_policy.hpp"
int main() {
  bool fitted, unconstrained, all_electron;
  std::size_t angular, atoms, nao, points;
  int major;
  while (std::cin >> fitted >> unconstrained >> all_electron >> angular >> atoms
                 >> nao >> points >> major)
    std::cout << generativeqc::dft::automatic_ks_force_tile(
        fitted, unconstrained, all_electron, angular, atoms, nao, points, major) << '\n';
}
"""
    )
    exe = required_native_cxx.build_executable(
        [unit],
        tmp_path / "force_tiles",
        compile_args=(
            "-std=c++20",
            "-I" + str(Path(__file__).resolve().parents[2] / "src"),
        ),
    )
    eligible = (1, 1, 1, 2, 96, 768, 1 << 20, 8)
    cases = [(eligible, 1024)]
    for index, value in (
        (0, 0),
        (1, 0),
        (2, 0),
        (3, 3),
        (4, 47),
        (5, 511),
        (6, (1 << 19) - 1),
        (7, 7),
        (7, 0),
    ):
        row = list(eligible)
        row[index] = value
        cases.append((tuple(row), 256))
    for major in (8, 9, 10, 12):
        for atoms in (48, 128, 129, 144, 300):
            cases.append(((1, 1, 1, 2, atoms, 512, 1 << 19, major), 1024))
    result = subprocess.run(
        [str(exe)],
        input="".join(" ".join(map(str, row)) + "\n" for row, _ in cases),
        text=True,
        capture_output=True,
        check=True,
        timeout=15,
    )
    assert list(map(int, result.stdout.split())) == [expected for _, expected in cases]


def test_direct_scf_tiles_are_independent_of_gpu_generation(
    tmp_path: Path, required_native_cxx: NativeCxx
) -> None:
    """Direct semilocal defaults need no device profile, size or FP64 capability."""
    unit = tmp_path / "direct_tiles.cpp"
    unit.write_text(
        r"""
#include <iostream>
#include "dft/ks_tile_policy.hpp"
int main() {
  bool unconstrained;
  std::size_t requested, nao, points;
  int major, ratio;
  while (std::cin >> requested >> unconstrained >> nao >> points >> major >> ratio)
    std::cout << generativeqc::dft::automatic_ks_scf_tile(
        requested, false, unconstrained, nao, points, false, major, ratio) << '\n';
}
"""
    )
    executable = required_native_cxx.build_executable(
        [unit],
        tmp_path / "direct_tiles",
        compile_args=(
            "-std=c++20",
            "-I" + str(Path(__file__).resolve().parents[2] / "src"),
        ),
    )
    cases: list[tuple[tuple[int, ...], int]] = []
    for major, ratio in ((0, 0), (6, 64), (7, 2), (8, 2), (8, 64), (9, 2), (12, 64)):
        for nao, points in ((1, 1), (511, (1 << 19) - 1), (768, 1 << 20)):
            cases.append(((0, 1, nao, points, major, ratio), 1024))
            cases.append(((0, 0, nao, points, major, ratio), 256))
        for requested in (1, 31, 256, 512, 1024, 4096):
            cases.append(((requested, 0, 1, 1, major, ratio), requested))
    inputs = "".join(" ".join(map(str, row)) + "\n" for row, _ in cases)
    result = subprocess.run(
        [str(executable)],
        input=inputs,
        text=True,
        capture_output=True,
        check=True,
        timeout=15,
    )
    assert list(map(int, result.stdout.split())) == [expected for _, expected in cases]


def test_nonlocal_scf_tiles_distinguish_fitted_and_direct_owners(
    tmp_path: Path, required_native_cxx: NativeCxx
) -> None:
    """Small FP64 owners use 1024; large owners retain their fitted/Direct policy."""
    unit = tmp_path / "nonlocal_tiles.cpp"
    unit.write_text(
        r"""
#include <iostream>
#include "dft/ks_tile_policy.hpp"
int main() {
  std::size_t requested, nao, points;
  bool qualified, unconstrained, fitted;
  int major, ratio;
  while (std::cin >> requested >> qualified >> unconstrained >> nao >> points >> major >> ratio
                 >> fitted)
    std::cout << generativeqc::dft::automatic_ks_scf_tile(
        requested, qualified, unconstrained, nao, points, true, major, ratio, fitted) << '\n';
}
"""
    )
    executable = required_native_cxx.build_executable(
        [unit],
        tmp_path / "nonlocal_tiles",
        compile_args=(
            "-std=c++20",
            "-I" + str(Path(__file__).resolve().parents[2] / "src"),
        ),
    )
    cases = []
    for fitted, large_tile in ((0, 1024), (1, 512)):
        cases.extend(
            [
                ((0, 1, 1, 122, 1 << 17, 9, 2, fitted), 1024),
                ((0, 1, 1, 122, 583_326, 9, 2, fitted), 1024),
                ((0, 1, 1, 511, 1 << 19, 9, 2, fitted), 1024),
                ((0, 1, 1, 512, 1 << 19, 9, 2, fitted), large_tile),
                ((0, 1, 1, 512, (1 << 19) - 1, 9, 2, fitted), 256),
            ]
        )
        for nao in (122, 768):
            cases.extend(
                [
                    ((256, 1, 1, nao, 1 << 20, 9, 2, fitted), 256),
                    ((2048, 1, 1, nao, 1 << 20, 9, 2, fitted), 2048),
                    ((0, 0, 1, nao, 1 << 20, 9, 2, fitted), 256),
                    ((0, 1, 0, nao, 1 << 20, 9, 2, fitted), 256),
                    ((0, 1, 1, nao, 1 << 20, 12, 64, fitted), 256),
                    ((0, 1, 1, nao, 1 << 20, 7, 2, fitted), 256),
                    ((0, 1, 1, nao, 1 << 20, 9, 0, fitted), 256),
                ]
            )
    result = subprocess.run(
        [str(executable)],
        input="".join(" ".join(map(str, row)) + "\n" for row, _ in cases),
        text=True,
        capture_output=True,
        check=True,
        timeout=15,
    )
    assert list(map(int, result.stdout.split())) == [expected for _, expected in cases]


def test_compact_gradient_scf_uses_measured_headroom(
    tmp_path: Path, required_native_cxx: NativeCxx
) -> None:
    """Compact gradient workloads step down through both bounded SCF tiles."""
    unit = tmp_path / "compact_tiles.cpp"
    unit.write_text(
        r"""
#include "dft/ks_tile_policy.hpp"
using generativeqc::dft::compact_gradient_scf_tile;
constexpr std::size_t reserve = 1ULL << 30;
constexpr std::size_t bytes_per_point = 2 * 4 * 8 * 128;
static_assert(compact_gradient_scf_tile(128, 65536, false, reserve + 4096 * bytes_per_point, 9, 2) == 4096);
static_assert(compact_gradient_scf_tile(128, 65536, false, reserve + 4096 * bytes_per_point - 1, 9, 2) == 2048);
static_assert(compact_gradient_scf_tile(128, 65536, false, reserve + 2048 * bytes_per_point - 1, 9, 2) == 1024);
static_assert(compact_gradient_scf_tile(129, 65536, false, reserve * 2, 9, 2) == 1024);
static_assert(compact_gradient_scf_tile(128, 65535, false, reserve * 2, 9, 2) == 1024);
static_assert(compact_gradient_scf_tile(128, 1048577, false, reserve * 2, 9, 2) == 1024);
static_assert(compact_gradient_scf_tile(128, 65536, true, reserve * 2, 9, 2) == 1024);
// Low-FP64 high-SM devices (compute_major >= 8, fp32_fp64_ratio > 2) step down
// from 16384 through 1024 within the same 1 GiB headroom reserve up to 256 AOs.
static_assert(compact_gradient_scf_tile(128, 65536, false, reserve + 16384 * bytes_per_point, 12, 64) == 16384);
static_assert(compact_gradient_scf_tile(128, 65536, false, reserve + 16384 * bytes_per_point - 1, 12, 64) == 8192);
static_assert(compact_gradient_scf_tile(128, 65536, false, reserve + 8192 * bytes_per_point - 1, 12, 64) == 4096);
static_assert(compact_gradient_scf_tile(128, 65536, false, reserve + 4096 * bytes_per_point - 1, 12, 64) == 2048);
static_assert(compact_gradient_scf_tile(128, 65536, false, reserve + 2048 * bytes_per_point - 1, 12, 64) == 1024);
static_assert(compact_gradient_scf_tile(130, 65536, false, reserve * 2, 12, 64) == 16384);
static_assert(compact_gradient_scf_tile(257, 65536, false, reserve * 2, 12, 64) == 1024);
static_assert(compact_gradient_scf_tile(128, 65536, false, reserve * 2, 7, 64) == 1024);
static_assert(compact_gradient_scf_tile(128, 65536, true, reserve * 2, 12, 64) == 1024);
int main() {}
"""
    )
    required_native_cxx.build_executable(
        [unit],
        tmp_path / "compact_tiles",
        compile_args=(
            "-std=c++20",
            "-I" + str(Path(__file__).resolve().parents[2] / "src"),
        ),
    )
