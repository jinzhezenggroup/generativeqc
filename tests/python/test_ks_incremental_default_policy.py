"""Executable automatic Direct J/K admission contract, without a GPU."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from benchmarks.ks_incremental_default import incremental_expectation

if TYPE_CHECKING:
    from conftest import NativeCxx

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("selector", ("unset", "off"))
@pytest.mark.parametrize("mode", ("direct", "df"))
@pytest.mark.parametrize("budget_fock", (False, True))
@pytest.mark.parametrize("phase", ("cold", "warm", "moved", "moved-warm", "reset"))
def test_campaign_incremental_expectation_uses_numerical_route(
    selector: str, mode: str, budget_fock: bool, phase: str
) -> None:
    """Strict Fast fallback must not be excluded from a reusable FP64 path."""
    requested, active = incremental_expectation(
        selector=selector, mode=mode, budget_fock=budget_fock, phase=phase
    )
    if selector == "off" or mode == "df" or budget_fock:
        assert not requested and not active
    else:
        assert requested
        assert active == (phase in ("cold", "moved", "reset"))


def test_auto_cold_guard_truth_table(tmp_path: Path, native_cxx: NativeCxx) -> None:
    """Compile the production constexpr policy; every exclusion must refuse."""
    source = tmp_path / "incremental_auto.cpp"
    source.write_text(
        """
#include <array>
#include <cassert>
#include <cstddef>
#include <limits>
#include "dft/ks_incremental_policy.hpp"
using generativeqc::dft::KsIncrementalColdAutoDomain;
using generativeqc::dft::admit_ks_incremental_anchor;
using generativeqc::dft::admit_ks_incremental_cold_auto;
using generativeqc::dft::ks_incremental_solve_active;
int main() {
  constexpr KsIncrementalColdAutoDomain good{true, 768, 96, true, true, true, true, true};
  static_assert(admit_ks_incremental_cold_auto(good));
  for (std::size_t n : std::array<std::size_t, 3>{0, 1, 63}) {
    auto probe = good; probe.public_aos = n;
    assert(!admit_ks_incremental_cold_auto(probe));
  }
  for (std::size_t n : std::array<std::size_t, 6>{64, 128, 384, 768, 769, 1200}) {
    auto probe = good; probe.public_aos = n;
    assert(admit_ks_incremental_cold_auto(probe));
  }
  for (std::size_t atoms : std::array<std::size_t, 2>{0, 1}) {
    auto probe = good; probe.atoms = atoms;
    assert(!admit_ks_incremental_cold_auto(probe));
  }
  auto large_hybrid = good;
  large_hybrid.atoms = 144;
  large_hybrid.public_aos = 1152;
  assert(admit_ks_incremental_cold_auto(large_hybrid));
  for (int guard = 0; guard < 6; ++guard) {
    auto probe = good;
    switch (guard) {
      case 0: probe.requested = false; break;
      case 1: probe.exact_fp64_direct_hybrid = false; break;
      case 2: probe.standard_default_grid = false; break;
      case 3: probe.through_d_shells = false; break;
      case 4: probe.all_electron = false; break;
      case 5: probe.no_resource_ledger = false; break;
    }
    assert(!admit_ks_incremental_cold_auto(probe));
  }
  auto coulomb = good;
  coulomb.exact_fp64_direct_hybrid = false;
  coulomb.exact_fp64_direct_coulomb = true;
  for (std::size_t n : {512U, 768U, 1152U, 1536U, 1537U, 2400U}) {
    coulomb.public_aos = n;
    assert(admit_ks_incremental_cold_auto(coulomb));
  }
  for (std::size_t n : {0U, 511U}) {
    auto probe = coulomb; probe.public_aos = n;
    assert(!admit_ks_incremental_cold_auto(probe));
  }
  coulomb.atoms = 47;
  assert(!admit_ks_incremental_cold_auto(coulomb));
  coulomb.atoms = 144;
  coulomb.public_aos = 1152;
  assert(admit_ks_incremental_cold_auto(coulomb));
  for (int guard = 0; guard < 6; ++guard) {
    auto probe = coulomb;
    switch (guard) {
      case 0: probe.requested = false; break;
      case 1: probe.exact_fp64_direct_coulomb = false; break;
      case 2: probe.standard_default_grid = false; break;
      case 3: probe.through_d_shells = false; break;
      case 4: probe.all_electron = false; break;
      case 5: probe.no_resource_ledger = false; break;
    }
    assert(!admit_ks_incremental_cold_auto(probe));
  }
  // The actual marginal bytes, not the atom/AO dimensions, decide capacity.
  assert(admit_ks_incremental_anchor(1024, 1088, 2048));
  assert(!admit_ks_incremental_anchor(1024, 1088, 2047));
  assert(!admit_ks_incremental_anchor(1024, 1088, 1024));
  assert(!admit_ks_incremental_anchor(1024, 512, 2048));
  constexpr auto max = std::numeric_limits<std::size_t>::max();
  assert(admit_ks_incremental_anchor(max - 16, max - 15, max));
  assert(!admit_ks_incremental_anchor(max - 16, max, max));
  // Seed provenance is independent of storage representation. In particular,
  // automatic Huckel/MINAO cold guesses arrive as non-null density buffers.
  for (bool prepared : {false, true})
    for (bool automatic : {false, true})
      for (bool warm : {false, true}) {
        assert(ks_incremental_solve_active(prepared, automatic, warm, false, false)
               == (prepared && !warm));
        assert(ks_incremental_solve_active(prepared, automatic, warm, true, true)
               == (prepared && !warm));
        assert(ks_incremental_solve_active(prepared, automatic, warm, true, false)
               == (prepared && !warm && !automatic));
      }
}
""",
        encoding="utf-8",
    )
    executable = native_cxx.build_executable(
        [source],
        tmp_path / "incremental_auto",
        compile_args=("-std=c++20", f"-I{ROOT / 'src'}"),
    )
    result = subprocess.run(
        [executable], capture_output=True, text=True, timeout=10, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
