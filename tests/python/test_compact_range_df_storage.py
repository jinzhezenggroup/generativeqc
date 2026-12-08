"""Run the actual compact DF storage rules and the native copy-out on a CPU."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from generativeqc import _native
from generativeqc.ks_diagnostics import _execution_selection

if TYPE_CHECKING:
    from conftest import NativeCxx


def test_compact_range_df_boundaries_and_observed_storage(
    tmp_path: Path, required_native_cxx: NativeCxx
) -> None:
    """Reject ineligible contracts before selecting the packed owner."""
    root = Path(__file__).resolve().parents[2]
    exe = required_native_cxx.build_executable(
        [root / "tests/native/compact_range_df_storage_probe.cpp"],
        tmp_path / "compact_range_df_storage",
        compile_args=("-std=c++20", f"-I{root / 'src'}", f"-I{root / 'include'}"),
    )
    subprocess.run([str(exe)], check=True, timeout=15)


@pytest.mark.parametrize("index", [None, 0])
@pytest.mark.parametrize("eligible", [True, False])
def test_untraced_ks_selection_handles_missing_owner_and_observed_actions(
    index: int | None, eligible: bool
) -> None:
    """Dense, absent and replayed owners retain distinct meanings in Python."""

    class Library:
        available = True

        def read(self, *args: Any) -> int:
            if not self.available:
                return _native.STATUS_NOT_IMPLEMENTED
            values, count = args[-2:]
            absent = (1 << 64) - 1
            values[:count] = (
                0,
                absent,
                0,
                0,
                1,
                2,
                0,
                1,
                absent,
                0,
                4096,
                absent,
                0,
                0,
                0,
                12,
                0,
                3,
                0,
                int(eligible),
                4,
                1,
                32,
                33,
                2,
            )
            return 0

        generativeqc_internal_calculation_get_ks_execution_selection_v1 = read
        generativeqc_internal_batch_get_ks_execution_selection_v1 = read

    library = Library()
    result = _execution_selection(library, None, index)
    assert result is not None
    assert result["full_range_storage"] == 0
    assert result["erf_storage"] is None
    assert result["df_erf_response_refused"] is True
    assert result["exact_erf_actions"] == 2
    assert result["geometry_rys_actions"] == 0
    assert result["gpu_replay_erf_actions"] == 1
    assert result["occupied_xc_provisional_builds"] == 3
    assert result["compact_range_df_eligible"] is eligible
    assert result["frontier_probe_energies"] == 4
    assert result["frontier_restarts"] == 1
    assert result["frontier_discarded_iterations"] == 32
    assert result["frontier_discarded_fock_builds"] == 33
    assert result["frontier_outcome"] == 2
    library.available = False
    assert _execution_selection(library, None, index) is None
