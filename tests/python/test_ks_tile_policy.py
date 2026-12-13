"""Exercise native automatic tiling without requiring a CUDA device."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest

if TYPE_CHECKING:
    from conftest import NativeCxx


def test_compact_range_df_tiles_provider_and_observed_descent(
    tmp_path: Path, required_native_cxx: NativeCxx
) -> None:
    """Match the force tile only after automatic SCF and workspace admission."""
    root = Path(__file__).resolve().parents[2]
    source = tmp_path / "compact_xc_tiles.cpp"
    source.write_text(r"""
#include <cassert>
#include "api/ks_diagnostic.hpp"
#include "dft/ks_tile_policy.hpp"

int main() {
  using namespace generativeqc;
  using namespace dft;
  constexpr std::size_t nao=96, points=1U<<17, incumbent=1024, tile=8192;
  constexpr std::size_t quote=(1ULL<<30)+2*4*sizeof(double)*nao*tile;
  const auto eligible = compact_range_df_xc_automatic(true, true, true, true, 9, 2);
  assert(eligible);
  assert(!compact_range_df_xc_automatic(false, true, true, true, 9, 2));
  assert(!compact_range_df_xc_automatic(true, false, true, true, 9, 2));
  assert(!compact_range_df_xc_automatic(true, true, false, true, 9, 2));
  assert(!compact_range_df_xc_automatic(true, true, true, true, 12, 64));
  assert(!compact_range_df_xc_automatic(true, true, true, true, 7, 2));
  const auto explicit_force = compact_range_df_xc_automatic(true, true, true, false, 9, 2);
  assert(!explicit_force);
  assert(compact_range_df_force_tile(explicit_force, nao, tile, 512, quote) == 512);
  const auto scf = compact_gradient_scf_tile(nao, points, false, quote, 9, 2, eligible);
  const auto descended = compact_gradient_scf_tile(nao, points, false, quote-1, 9, 2, eligible);
  assert(scf == 8192 && descended == 4096);
  assert(compact_range_df_force_tile(eligible, nao, scf, incumbent, quote) == tile);
  assert(compact_range_df_force_tile(eligible, nao, scf, incumbent, quote-1) == incumbent);
  assert(compact_range_df_force_tile(eligible, nao, descended, incumbent, quote-1) == 4096);
  assert(compact_range_df_indexed_vxc(eligible, scf, false));
  assert(!compact_range_df_indexed_vxc(eligible, scf, true));
  assert(!compact_range_df_indexed_vxc(eligible, descended, false));
  assert(!compact_range_df_indexed_vxc(eligible, incumbent, false));
  assert(!compact_range_df_indexed_vxc(explicit_force, scf, false));

  constexpr std::size_t resident = 256ULL<<20, provider_cap = 128ULL<<20;
  constexpr std::size_t joint = resident + provider_cap;
  assert(compact_range_df_potential_budget(provider_cap, joint, resident, provider_cap) == provider_cap);
  assert(compact_range_df_potential_budget(provider_cap, joint-1, resident, provider_cap) == provider_cap-1);
  assert(compact_range_df_potential_budget(provider_cap, joint, resident, provider_cap-1) == provider_cap-1);
  assert(compact_range_df_potential_budget(provider_cap, resident-1, resident, provider_cap) == 0);
  constexpr std::size_t live_with_resident = quote+resident-1;
  assert(compact_range_df_force_tile(eligible, nao, scf, incumbent, live_with_resident-resident) == incumbent);

  std::optional<ScfDiagnostic> output(std::in_place);
  auto& observed=output->execution_selection.emplace();
  observed.scf_tile_points=descended;
  observed.force_tile_points=compact_range_df_force_tile(eligible, nao, descended, incumbent, quote-1);
  observed.compact_xc_eligible=eligible;
  observed.compact_xc_force_matched=observed.scf_tile_points==observed.force_tile_points;
  observed.compact_xc_descended=compact_range_df_xc_descended(eligible, descended);
  auto payload=KsExecutionSelection{}.values();
  assert(api::copy_ks_execution_selection(output, payload.data(), payload.size())==GENERATIVEQC_STATUS_SUCCESS);
  assert(payload[10]==4096 && payload[11]==4096);
  assert(payload[12]==1 && payload[13]==1 && payload[14]==1 && payload[16]==0);
}
""")
    exe = required_native_cxx.build_executable(
        [source],
        tmp_path / "compact_xc_tiles",
        compile_args=("-std=c++20", f"-I{root / 'src'}", f"-I{root / 'include'}"),
    )
    subprocess.run([str(exe)], check=True, timeout=15)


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
using generativeqc::dft::compact_gradient_scf_retry_tile;
using generativeqc::dft::compact_gradient_scf_tile;
constexpr std::size_t reserve = 1ULL << 30;
constexpr std::size_t bytes_per_point = 2 * 4 * 8 * 128;
constexpr std::size_t uks_bytes_per_point = 3 * 4 * 8 * 128;
static_assert(compact_gradient_scf_tile(128, 65536, false, reserve + 4096 * bytes_per_point, 9, 2) == 4096);
static_assert(compact_gradient_scf_tile(128, 65536, false, reserve + 4096 * bytes_per_point - 1, 9, 2) == 2048);
static_assert(compact_gradient_scf_tile(128, 65536, false, reserve + 2048 * bytes_per_point - 1, 9, 2) == 1024);
static_assert(compact_gradient_scf_tile(129, 65536, false, reserve * 2, 9, 2) == 1024);
static_assert(compact_gradient_scf_tile(128, 65535, false, reserve * 2, 9, 2) == 1024);
static_assert(compact_gradient_scf_tile(128, 1048577, false, reserve * 2, 9, 2) == 1024);
static_assert(compact_gradient_scf_tile(128, 65536, true, reserve * 2, 9, 2) == 1024);
static_assert(compact_gradient_scf_tile(128, 65536, false, reserve * 2, 9, 2, false, 2) == 1024);
// Low-FP64 high-SM devices (compute_major >= 8, fp32_fp64_ratio > 2) step down
// from 16384 through 1024 within the same 1 GiB headroom reserve up to 256 AOs
// for GGA/hybrid RKS, and up to 128 AOs for UKS (accounting for both spin channels).
static_assert(compact_gradient_scf_tile(128, 65536, false, reserve + 16384 * bytes_per_point, 12, 64) == 16384);
static_assert(compact_gradient_scf_tile(128, 65536, false, reserve + 16384 * bytes_per_point - 1, 12, 64) == 8192);
static_assert(compact_gradient_scf_tile(128, 65536, false, reserve + 8192 * bytes_per_point - 1, 12, 64) == 4096);
static_assert(compact_gradient_scf_tile(128, 65536, false, reserve + 4096 * bytes_per_point - 1, 12, 64) == 2048);
static_assert(compact_gradient_scf_tile(128, 65536, false, reserve + 2048 * bytes_per_point - 1, 12, 64) == 1024);
// Even with an in-scope compact candidate, the low-FP64 descent is unchanged.
static_assert(compact_gradient_scf_tile(128, 65536, false, reserve + 16384 * bytes_per_point, 12, 64, true) == 16384);
static_assert(compact_gradient_scf_tile(128, 65536, false, reserve + 16384 * bytes_per_point - 1, 12, 64, true) == 8192);
static_assert(compact_gradient_scf_tile(128, 65536, false, reserve + 8192 * bytes_per_point - 1, 12, 64, true) == 4096);
static_assert(compact_gradient_scf_tile(128, 65536, false, reserve + 4096 * bytes_per_point - 1, 12, 64, true) == 2048);
static_assert(compact_gradient_scf_tile(128, 65536, false, reserve + 2048 * bytes_per_point - 1, 12, 64, true) == 1024);
static_assert(compact_gradient_scf_tile(130, 65536, false, reserve * 2, 12, 64) == 16384);
static_assert(compact_gradient_scf_tile(257, 65536, false, reserve * 2, 12, 64) == 1024);
static_assert(compact_gradient_scf_tile(128, 65536, false, reserve * 2, 7, 64) == 1024);
// Compact UKS GGA/hybrid (nao <= 128) steps down using 3 * 4 * 8 * nao bytes/point.
static_assert(compact_gradient_scf_tile(128, 65536, false, reserve + 16384 * uks_bytes_per_point, 12, 64, false, 2) == 16384);
static_assert(compact_gradient_scf_tile(128, 65536, false, reserve + 16384 * uks_bytes_per_point - 1, 12, 64, false, 2) == 8192);
static_assert(compact_gradient_scf_tile(128, 65536, false, reserve + 8192 * uks_bytes_per_point - 1, 12, 64, false, 2) == 4096);
static_assert(compact_gradient_scf_tile(128, 65536, false, reserve + 4096 * uks_bytes_per_point - 1, 12, 64, false, 2) == 2048);
static_assert(compact_gradient_scf_tile(128, 65536, false, reserve + 2048 * uks_bytes_per_point - 1, 12, 64, false, 2) == 1024);
static_assert(compact_gradient_scf_tile(129, 65536, false, reserve * 2, 12, 64, false, 2) == 1024);
// Compact meta-GGA (requires_tau=true, nao <= 128) selects 16384 when it fits
// and retreats directly to 1024 (skipping the slower 2048..8192 point-batch valley).
static_assert(compact_gradient_scf_tile(128, 65536, true, reserve + 16384 * bytes_per_point, 12, 64, false, 1) == 16384);
static_assert(compact_gradient_scf_tile(128, 65536, true, reserve + 16384 * bytes_per_point - 1, 12, 64, false, 1) == 1024);
static_assert(compact_gradient_scf_tile(129, 65536, true, reserve * 2, 12, 64, false, 1) == 1024);
static_assert(compact_gradient_scf_tile(128, 65536, true, reserve + 16384 * uks_bytes_per_point, 12, 64, false, 2) == 16384);
static_assert(compact_gradient_scf_tile(128, 65536, true, reserve + 16384 * uks_bytes_per_point - 1, 12, 64, false, 2) == 1024);
static_assert(compact_gradient_scf_tile(129, 65536, true, reserve * 2, 12, 64, false, 2) == 1024);
static_assert(compact_gradient_scf_tile(128, 65536, true, reserve * 2, 7, 64, false, 1) == 1024);
// Bounded allocation-failure retries match the same descent semantics.
static_assert(compact_gradient_scf_retry_tile(16384, true, false) == 8192);
static_assert(compact_gradient_scf_retry_tile(2048, true, false) == 1024);
static_assert(compact_gradient_scf_retry_tile(1024, true, false) == 256);
static_assert(compact_gradient_scf_retry_tile(16384, true, true) == 1024);
static_assert(compact_gradient_scf_retry_tile(1024, true, true) == 256);
static_assert(compact_gradient_scf_retry_tile(1024, false, false) == 256);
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


@pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_RESOURCE_CUDA_TEST") != "1"
    or not os.environ.get("SLURM_JOB_ID"),
    reason="requires an explicitly Slurm-allocated GPU",
)
def test_cuda_compact_uks_and_metagga_tile_selection_and_promises() -> None:
    """Verify live automatic SCF/force tiles, parity, AO cap, and resource promises (#3521)."""
    from generativeqc import Calculator, GridSpec, KsOptions
    from generativeqc_compiler.common.resources import ResourceBudget

    from benchmarks._cases import benchmark_cases
    from benchmarks.cosx_rik_crossover import _resolve_auxiliary_basis

    shared = benchmark_cases()
    water4 = shared["water-tetramer-def2-svp-spherical"].atoms
    water8 = shared["water-octamer-s4-def2-svp-spherical"].atoms
    aux = _resolve_auxiliary_basis("cc-pvdz-jkfit-hco")
    grid = GridSpec(radial_points=32, angular_polar=16, angular_azimuth=32)

    # 1. Compact nao=96 (<=128): automatic UKS and meta-GGA select 16384 on low-FP64
    #    devices while keeping force_tile_points independently at 1024 and matching
    #    explicit tile_points=1024 energies and forces.
    for method in ("r2scan-rks", "r2scan-uks", "pbe-uks"):
        auto_res = Calculator(
            method,
            basis="def2-svp",
            auxiliary_basis=aux,
            basis_representation="spherical",
            device="cuda",
            density_fitting="cuda",
            ks_options=KsOptions(grid=grid),
            energy_tolerance=1e-11,
            density_tolerance=1e-9,
        ).singlepoint(water4, properties=("energy", "forces"))
        ref_res = Calculator(
            method,
            basis="def2-svp",
            auxiliary_basis=aux,
            basis_representation="spherical",
            device="cuda",
            density_fitting="cuda",
            ks_options=KsOptions(grid=grid, tile_points=1024, force_tile_points=1024),
            energy_tolerance=1e-11,
            density_tolerance=1e-9,
        ).singlepoint(water4, properties=("energy", "forces"))
        assert auto_res.converged and ref_res.converged
        sel = auto_res.ks_diagnostic.to_payload()["execution_selection"]
        # Meta-GGA skips the regressing 2048..8192 compact-batch valley (16384 or 1024 only);
        # UKS GGA/hybrid may validly step down through 8192/4096/2048 under tight free VRAM.
        allowed_scf_tiles = (
            (1024, 16384)
            if method.startswith("r2scan")
            else (1024, 2048, 4096, 8192, 16384)
        )
        assert sel["scf_tile_points"] in allowed_scf_tiles
        assert sel["force_tile_points"] == 1024
        assert abs(auto_res.energy - ref_res.energy) < 1e-8
        np.testing.assert_allclose(auto_res.forces, ref_res.forces, atol=1e-7, rtol=0)

    # 2. Explicit ResourceBudget promise retains conservative 256-point SCF tile.
    promised = Calculator(
        "r2scan-uks",
        basis="def2-svp",
        auxiliary_basis=aux,
        basis_representation="spherical",
        device="cuda",
        density_fitting="cuda",
        ks_options=KsOptions(grid=grid),
        resource_budget=ResourceBudget(),
        energy_tolerance=1e-11,
        density_tolerance=1e-9,
    ).singlepoint(water4, properties=("energy",))
    assert promised.converged
    assert promised.ks_diagnostic.tile_points == 256

    # 3. Explicit force_tile_points override remains independent of SCF tile.
    override = Calculator(
        "pbe-uks",
        basis="def2-svp",
        auxiliary_basis=aux,
        basis_representation="spherical",
        device="cuda",
        density_fitting="cuda",
        ks_options=KsOptions(grid=grid, force_tile_points=512),
        energy_tolerance=1e-11,
        density_tolerance=1e-9,
    ).singlepoint(water4, properties=("energy", "forces"))
    assert override.converged
    assert (
        override.ks_diagnostic.to_payload()["execution_selection"]["force_tile_points"]
        == 512
    )

    # 4. Wider AO domain (nao=192 > 128) retains incumbent 1024 for meta-GGA and UKS.
    for method in ("r2scan-rks", "pbe-uks"):
        wide = Calculator(
            method,
            basis="def2-svp",
            auxiliary_basis=aux,
            basis_representation="spherical",
            device="cuda",
            density_fitting="cuda",
            ks_options=KsOptions(grid=grid),
            energy_tolerance=1e-11,
            density_tolerance=1e-9,
        ).singlepoint(water8, properties=("energy",))
        assert wide.converged
        assert wide.ks_diagnostic.tile_points == 1024
