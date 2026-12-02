"""Public dense KS reservations cannot fund optional retained local-AO maps.

Compile the actual native admission/accounting block and use the public planner
with the real bind/unbind/allocation ledger. CUDA allocation doubles do not
execute discovery, kernels, molecular forces or GPU performance qualification.
"""

from __future__ import annotations

import ctypes
import json
from types import SimpleNamespace
from typing import Any

import pytest
import test_ks_point_batch_resources as point_budget
from generativeqc import ResourceBudget, resources_ks
from generativeqc.ks import KsOptions
from generativeqc.resources_native import NativeDeviceLedger
from generativeqc_compiler.common.resources import plan_resources
from generativeqc_compiler.dft.grid import GridSpec

native_probe = point_budget.native_probe
ACTIVE = "GENERATIVEQC_CUDA_KS_ACTIVE_AO"


def _fleet_probe_library(
    native_probe: Any,
    policy_library: ctypes.CDLL,
    monkeypatch: pytest.MonkeyPatch,
    *,
    expected_nao: int,
) -> Any:
    """Combine the probe's CUDA leaves with real, device-free fleet accounting."""
    monkeypatch.setattr(resources_ks, "_cuda_library_identity", lambda _: {})

    def matrix(nao: int, output: Any) -> int:
        assert nao == expected_nao
        output._obj.value = 0
        return 0

    return SimpleNamespace(
        generativeqc_method_from_name=policy_library.generativeqc_method_from_name,
        generativeqc_ks_catalog_plan_v1=policy_library.generativeqc_ks_catalog_plan_v1,
        generativeqc_ks_resource_inventory_version_v1=lambda: 1,
        generativeqc_ks_options_version=lambda: 1,
        generativeqc_resource_ks_matrix_provider_cuda_v1=matrix,
        generativeqc_resource_ks_cuda_host_fleet_v1=(
            policy_library.generativeqc_resource_ks_cuda_host_fleet_v1
        ),
        generativeqc_resource_ks_cuda_fleet_v1=(
            policy_library.generativeqc_resource_ks_cuda_fleet_v1
        ),
        **{
            name: getattr(native_probe, name)
            for name in (
                "generativeqc_resource_ks_cuda_v1",
                "generativeqc_resource_ks_cuda_v2",
                "generativeqc_resource_quadrature_cuda_v1",
                "generativeqc_resource_ledger_create_v1",
                "generativeqc_resource_ledger_destroy_v1",
                "generativeqc_resource_ledger_bind_v1",
                "generativeqc_resource_ledger_read_v1",
                "generativeqc_resource_ks_cuda_force_limits_v1",
            )
        },
    )


def _request(library: Any, count: int, *, method: str = "pbe-rks") -> Any:
    return resources_ks.ks_resource_request(
        [point_budget.H2] * count,
        backend="cuda",
        library=library,
        method=method,
        ks_options=KsOptions(grid=GridSpec()),
    )


def _selection(monkeypatch: pytest.MonkeyPatch, mode: str | None) -> None:
    if mode is None:
        monkeypatch.delenv(ACTIVE, raising=False)
    else:
        monkeypatch.setenv(ACTIVE, mode)


def _bind(probe: Any, ledger: NativeDeviceLedger) -> None:
    probe.generativeqc_resource_tracking_begin_v1.argtypes = [ctypes.c_uint]
    assert probe.generativeqc_resource_tracking_begin_v1(1) == 0
    assert probe.generativeqc_resource_ledger_bind_v1(ledger.handle) == 0


def _unbind(probe: Any) -> None:
    probe.generativeqc_resource_tracking_end_v1.argtypes = [
        ctypes.POINTER(ctypes.c_uint64)
    ] * 2
    peak, samples = ctypes.c_uint64(), ctypes.c_uint64()
    assert (
        probe.generativeqc_resource_tracking_end_v1(
            ctypes.byref(peak), ctypes.byref(samples)
        )
        == 0
    )


@pytest.mark.parametrize("spins", [1, 2])
@pytest.mark.parametrize("mode", [None, "0", "1"])
@pytest.mark.parametrize("count", [1, 2048])
@pytest.mark.parametrize("explicit_limit", [False, True])
def test_public_map_fallback_preserves_fleet_force_and_rebuild(
    native_probe: Any,
    policy_library: ctypes.CDLL,
    monkeypatch: pytest.MonkeyPatch,
    spins: int,
    mode: str | None,
    count: int,
    explicit_limit: bool,
) -> None:
    _selection(monkeypatch, mode)
    for name in point_budget.CONTROLS:
        monkeypatch.delenv(name, raising=False)
    library = _fleet_probe_library(
        native_probe, policy_library, monkeypatch, expected_nao=2
    )
    request = _request(library, count, method="pbe-uks" if spins == 2 else "pbe-rks")
    plan = plan_resources([request], ResourceBudget()).require_feasible()
    if explicit_limit:
        plan = plan_resources(
            [request], ResourceBudget(device_bytes=plan.peak_bytes["device"])
        ).require_feasible()
    decisions = dict(request.candidates[0].decisions)
    assert decisions["xc_ao_selection"] == (
        "dense under the public device ledger; no optional map allowance"
    )
    row = json.loads(decisions["item_device_inventory"])[0]
    mandatory = sum(row[key] for key in ("state", "xc", "coulomb"))
    force, cycles = 512 << 20, 3
    ledger = NativeDeviceLedger(library, plan, owner="ks")
    try:
        result = (ctypes.c_uint64 * 6)()
        native_probe.active_fleet(
            ledger.handle, count, mandatory, force, spins, cycles, result
        )
        assert list(result) == [
            count * cycles,
            0,
            force,
            count * mandatory + force,
            0,
            0,
        ]
        assert ledger.to_dict()["live_bytes"] == 0
        _bind(native_probe, ledger)
        try:
            policy = (ctypes.c_uint64 * 9)()
            assert native_probe.active_policy(spins, False, policy) == 0
            requested = int(mode != "0")
            assert list(policy) == [
                requested,
                0,
                policy[2],
                policy[2],
                requested,
                0,
                0,
                49152 * 2 * 2,
                policy[2],
            ]
        finally:
            _unbind(native_probe)
        # Unbound preparation must recover the ordinary default. The ledger
        # object still exists, so this also rejects a process-global sticky veto.
        policy = (ctypes.c_uint64 * 9)()
        assert native_probe.active_policy(spins, False, policy) == 0
        assert list(policy[:2]) == [requested, requested]
        assert policy[3] - policy[2] == (3072 if requested else 0)
    finally:
        ledger.close()


@pytest.mark.parametrize("mode", [None, "0", "1", "", "yes", "2", "-1", "01"])
@pytest.mark.parametrize("host_unfused", [False, True])
def test_budget_fallback_does_not_bypass_control_or_capability_validation(
    native_probe: Any,
    policy_library: ctypes.CDLL,
    monkeypatch: pytest.MonkeyPatch,
    mode: str | None,
    host_unfused: bool,
) -> None:
    _selection(monkeypatch, mode)
    library = _fleet_probe_library(
        native_probe, policy_library, monkeypatch, expected_nao=2
    )
    request = _request(library, 1)
    ledger = NativeDeviceLedger(
        library, plan_resources([request], ResourceBudget()), owner="ks"
    )
    try:
        _bind(native_probe, ledger)
        try:
            result = (ctypes.c_uint64 * 9)()
            invalid = mode not in (None, "0", "1") or (mode == "1" and host_unfused)
            assert native_probe.active_policy(1, host_unfused, result) == int(invalid)
        finally:
            _unbind(native_probe)
    finally:
        ledger.close()


def test_map_diagnostic_does_not_add_a_cpu_policy() -> None:
    request = resources_ks.ks_resource_request([point_budget.H2])
    assert dict(request.candidates[0].decisions)["xc_ao_selection"] == "not applicable"
